package lpk

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"qwen4-bf16-deployer/internal/config"
)

const (
	defaultHTTPTimeout        = 20 * time.Second
	processStopTimeout        = 2 * time.Minute
	ownershipRegisterTimeout  = 5 * time.Minute
	memoryReleaseTimeout      = 120 * time.Second
	memoryReleasePollInterval = 2 * time.Second
	serviceStartupTimeout     = 40 * time.Minute
	deploymentTimeout         = 12 * time.Hour

	progressCheckStart        = 0
	progressCheckSpan         = 5
	progressDownloadStart     = 5
	progressDownloadSpan      = 30
	progressVerifyStart       = 35
	progressVerifySpan        = 5
	progressTransferStart     = 40
	progressTransferSpan      = 15
	progressImageLoadStart    = 55
	progressImageLoadSpan     = 13
	progressCacheRestoreStart = 68
	progressCacheRestoreSpan  = 4
	progressStopStart         = 72
	progressStopSpan          = 3
	progressServiceStart      = 75
	progressServiceStartSpan  = 8
	progressWeightsStart      = 83
	progressWeightsSpan       = 8
	progressKVStart           = 91
	progressKVSpan            = 5
	progressKernelStart       = 96
	progressKernelSpan        = 2
	progressHealthStart       = 98
	progressHealthSpan        = 1
)

func (s *Server) hostPath(path string) string {
	return s.backendURL + "/model-host/v1" + path
}

func (s *Server) newRequestWithClient(ctx context.Context, client *http.Client, method, targetURL string, body io.Reader, contentType, userID string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, targetURL, body)
	if err != nil {
		return nil, err
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if strings.TrimSpace(userID) != "" {
		req.Header.Set("X-HC-User-ID", strings.TrimSpace(userID))
	}
	return client.Do(req)
}

func (s *Server) doJSONWithClient(ctx context.Context, client *http.Client, method, targetURL string, payload any, userID string) (*http.Response, error) {
	var body io.Reader
	ct := ""
	if payload != nil {
		raw, err := json.Marshal(payload)
		if err != nil {
			return nil, err
		}
		body = bytes.NewReader(raw)
		ct = "application/json"
	}
	return s.newRequestWithClient(ctx, client, method, targetURL, body, ct, userID)
}

func (s *Server) doJSON(ctx context.Context, method, targetURL string, payload any, userID string) (*http.Response, error) {
	return s.doJSONWithClient(ctx, s.client, method, targetURL, payload, userID)
}

func (s *Server) postHostJSON(ctx context.Context, path string, body any, userID string, result any) error {
	return s.postHostJSONWithClient(ctx, s.client, path, body, userID, result)
}

type hostHTTPError struct {
	StatusCode int
	Message    string
}

func (e *hostHTTPError) Error() string {
	return e.Message
}

func hostResponseErrorWithCode(statusCode int, status string, data []byte) error {
	message := strings.TrimSpace(string(data))
	var payload struct {
		Detail string `json:"detail"`
		Error  string `json:"error"`
		Err    string `json:"err"`
	}
	if len(data) > 0 && json.Unmarshal(data, &payload) == nil {
		switch {
		case strings.TrimSpace(payload.Detail) != "":
			message = payload.Detail
		case strings.TrimSpace(payload.Error) != "":
			message = payload.Error
		case strings.TrimSpace(payload.Err) != "":
			message = payload.Err
		}
	}
	if message == "" {
		message = status
	}
	sanitized := SanitizePublicText(message)
	if statusCode > 0 {
		return &hostHTTPError{StatusCode: statusCode, Message: sanitized}
	}
	return errors.New(sanitized)
}

func hostResponseError(status string, data []byte) error {
	return hostResponseErrorWithCode(0, status, data)
}

func (s *Server) postHostJSONWithClient(ctx context.Context, client *http.Client, path string, body any, userID string, result any) error {
	resp, err := s.doJSONWithClient(ctx, client, http.MethodPost, s.hostPath(path), body, userID)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return hostResponseErrorWithCode(resp.StatusCode, resp.Status, data)
	}
	if result != nil {
		return json.NewDecoder(resp.Body).Decode(result)
	}
	return nil
}

func (s *Server) fetchHostCapabilities(ctx context.Context, userID string) (HostCapabilities, error) {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/capabilities"), nil, userID)
	if err != nil {
		return HostCapabilities{}, fmt.Errorf("读取主项目能力失败: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return HostCapabilities{}, hostResponseError(resp.Status, body)
	}
	var caps HostCapabilities
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&caps); err != nil {
		return HostCapabilities{}, err
	}
	return caps, nil
}

func (s *Server) requireAria2Downloader(ctx context.Context, userID string) error {
	caps, err := s.fetchHostCapabilities(ctx, userID)
	if err != nil {
		return err
	}
	if caps.ArtifactDownloader != "aria2" || !caps.Capabilities["artifactDownload"] {
		return errors.New("主项目未启用必需的 Aria2 下载能力，无法准备模型与运行归档")
	}
	return nil
}

func (s *Server) requireSelectiveProcessStop(ctx context.Context, userID string) error {
	caps, err := s.fetchHostCapabilities(ctx, userID)
	if err != nil {
		return err
	}
	if !caps.Capabilities["selectiveProcessStop"] {
		return errors.New("主项目不支持选择性停止冲突模型（selectiveProcessStop），拒绝执行全局停服，请先升级 AI Pod")
	}
	return nil
}

func (s *Server) fetchHostDevices(ctx context.Context, userID string) ([]HostDevice, error) {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices"), nil, userID)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return nil, hostResponseError(resp.Status, body)
	}
	var hosts []HostDevice
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&hosts); err != nil {
		return nil, err
	}
	return hosts, nil
}

func (s *Server) fetchDeviceResources(ctx context.Context, serialNumber, userID string) (HostDeviceResources, error) {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/resources"), nil, userID)
	if err != nil {
		return HostDeviceResources{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return HostDeviceResources{}, hostResponseError(resp.Status, body)
	}
	var res HostDeviceResources
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&res); err != nil {
		return HostDeviceResources{}, err
	}
	if res.MemoryTotalBytes <= 0 && res.VRAMTotalBytes > 0 {
		res.MemoryTotalBytes = res.VRAMTotalBytes
		res.MemoryUsedBytes = res.VRAMUsedBytes
		res.MemoryAvailableBytes = res.VRAMAvailableBytes
	}
	return res, nil
}

func (s *Server) fetchProcessStatus(ctx context.Context, serialNumber, userID string) (HostProcessStatus, error) {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/process/status"), nil, userID)
	if err != nil {
		return HostProcessStatus{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return HostProcessStatus{}, hostResponseError(resp.Status, body)
	}
	var status HostProcessStatus
	if err := json.NewDecoder(io.LimitReader(resp.Body, 2<<20)).Decode(&status); err != nil {
		return HostProcessStatus{}, err
	}
	return status, nil
}

func (s *Server) fetchServiceResources(ctx context.Context, serialNumber, userID string) (HostServiceResourceUsage, error) {
	return s.fetchServiceResourcesForService(ctx, serialNumber, config.DefaultServiceName, userID)
}

func (s *Server) fetchServiceResourcesForService(ctx context.Context, serialNumber, serviceID, userID string) (HostServiceResourceUsage, error) {
	serviceID = strings.TrimSpace(serviceID)
	if serviceID == "" {
		serviceID = config.DefaultServiceName
	}
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/services/"+url.PathEscape(serviceID)+"/resources"), nil, userID)
	if err != nil {
		return HostServiceResourceUsage{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return HostServiceResourceUsage{}, fmt.Errorf("service resources returned %s", resp.Status)
	}
	var usage HostServiceResourceUsage
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&usage); err != nil {
		return HostServiceResourceUsage{}, err
	}
	return usage, nil
}

func (s *Server) estimatedNodeDiskUsage(target, variant string) (diskBytes, reclaimBytes, modelBytes int64) {
	if s.manifests == nil {
		return 0, 0, 0
	}
	target = strings.TrimSpace(target)
	if target == "" {
		target = config.TargetThor
	}
	variant = strings.TrimSpace(variant)
	if variant == "" {
		variant = config.DefaultModelVariant
	}
	modelBytes = s.manifests.ModelBytesForTargetAndVariant(target, variant)
	var imageBytes int64
	if rt, ok := s.manifests.RuntimeTargetForTargetAndVariant(target, variant); ok {
		imageBytes = max(rt.UnpackedSize, rt.Size)
	}
	return modelBytes + imageBytes, imageBytes, modelBytes
}

func hostDeviceMemoryUsed(resources HostDeviceResources) uint64 {
	used := resources.MemoryUsedBytes
	if resources.VRAMUsedBytes > used {
		used = resources.VRAMUsedBytes
	}
	if used <= 0 {
		return 0
	}
	return uint64(used)
}

func shouldUseUnifiedMemory(serviceUsage, deviceUsage uint64) bool {
	if deviceUsage == 0 {
		return false
	}
	if serviceUsage == 0 {
		return true
	}
	return deviceUsage > serviceUsage*2
}

// enrichDeploymentRecords refreshes per-node disk and memory usage for TP=2
// records, always taking the largest single-node value rather than summing
// across both Thor devices.
func (s *Server) enrichDeploymentRecords(ctx context.Context, records []DeploymentRecord, userID string) {
	if len(records) == 0 {
		return
	}
	enrichCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	serviceResources := make(map[string]HostServiceResourceUsage)
	serviceResourceFailed := make(map[string]bool)
	processStatuses := make(map[string]HostProcessStatus)
	processStatusFailed := make(map[string]bool)
	deviceResources := make(map[string]HostDeviceResources)
	deviceResourceFailed := make(map[string]bool)

	for index := range records {
		record := &records[index]
		fallbackDisk, fallbackReclaim, modelBytes := s.estimatedNodeDiskUsage(record.RuntimeProfile, record.ModelVariant)
		if isRecordActive(record.Status) {
			if record.DiskUsageBytes <= 0 && fallbackDisk > 0 {
				record.DiskUsageBytes = fallbackDisk
				record.ReclaimableBytes = fallbackReclaim
				record.DiskUsageEstimated = true
			}
			continue
		}

		serials := recordSerials(*record)
		if len(serials) == 0 {
			if record.DiskUsageBytes <= 0 && fallbackDisk > 0 {
				record.DiskUsageBytes = fallbackDisk
				record.ReclaimableBytes = fallbackReclaim
				record.DiskUsageEstimated = true
			}
			continue
		}

		var (
			maxDisk        int64
			maxReclaim     int64
			diskEstimated  bool
			maxMemoryUsage uint64
			memoryKnown    bool
		)
		for rank, serial := range serials {
			serviceID := serviceIDForRank(rank)
			resKey := serial + "|" + serviceID
			usage, usageFound := serviceResources[resKey]
			if !usageFound && !serviceResourceFailed[resKey] {
				fetched, err := s.fetchServiceResourcesForService(enrichCtx, serial, serviceID, userID)
				if err != nil {
					serviceResourceFailed[resKey] = true
				} else {
					serviceResources[resKey] = fetched
					usage = fetched
					usageFound = true
				}
			}

			nodeDisk, nodeReclaim := fallbackDisk, fallbackReclaim
			nodeEstimated := true
			if usageFound && usage.DiskUsageBytes > 0 {
				nodeDisk = usage.DiskUsageBytes
				nodeReclaim = usage.ReclaimableBytes
				nodeEstimated = usage.Estimated
				if !usage.IncludesBindMounts && modelBytes > 0 {
					nodeDisk += modelBytes
					nodeEstimated = true
				}
			}
			if nodeDisk > maxDisk {
				maxDisk = nodeDisk
			}
			if nodeReclaim > maxReclaim {
				maxReclaim = nodeReclaim
			}
			diskEstimated = diskEstimated || nodeEstimated

			if record.Status != "succeeded" {
				continue
			}

			status, statusFound := processStatuses[serial]
			if !statusFound && !processStatusFailed[serial] {
				fetched, err := s.fetchProcessStatus(enrichCtx, serial, userID)
				if err != nil {
					processStatusFailed[serial] = true
				} else {
					processStatuses[serial] = fetched
					status = fetched
					statusFound = true
				}
			}
			var usageBytes uint64
			if statusFound {
				if svc, ok := status.Services[serviceID]; ok {
					usageBytes = svc.MemoryUsage
					memoryKnown = true
				}
			}

			resources, resourcesFound := deviceResources[serial]
			if !resourcesFound && !deviceResourceFailed[serial] {
				fetched, err := s.fetchDeviceResources(enrichCtx, serial, userID)
				if err != nil {
					deviceResourceFailed[serial] = true
				} else {
					deviceResources[serial] = fetched
					resources = fetched
					resourcesFound = true
				}
			}
			if resourcesFound {
				unifiedUsage := hostDeviceMemoryUsed(resources)
				if unifiedUsage > 0 {
					memoryKnown = true
				}
				if shouldUseUnifiedMemory(usageBytes, unifiedUsage) {
					usageBytes = unifiedUsage
				}
			}
			if usageBytes > maxMemoryUsage {
				maxMemoryUsage = usageBytes
			}
		}

		record.DiskUsageBytes = maxDisk
		record.ReclaimableBytes = maxReclaim
		record.DiskUsageEstimated = diskEstimated
		if record.Status == "stopped" {
			record.MemoryUsageBytes = 0
		} else if record.Status == "succeeded" && memoryKnown {
			record.MemoryUsageBytes = maxMemoryUsage
		}
	}
}

func (s *Server) deviceRuntimeImageReady(ctx context.Context, serial, userID string, rt RuntimeTargetManifest) (ready bool, matchedID string, err error) {
	candidates := []string{}
	if rt.ImageID != "" {
		candidates = append(candidates, rt.ImageID)
	}
	if rt.ConfigImageID != "" && !strings.EqualFold(rt.ConfigImageID, rt.ImageID) {
		candidates = append(candidates, rt.ConfigImageID)
	}
	if len(candidates) == 0 {
		return false, "", nil
	}
	for _, cid := range candidates {
		resp, reqErr := s.doJSON(ctx, http.MethodPost, s.hostPath("/devices/"+url.PathEscape(serial)+"/images/status"), ImageStatusRequest{
			Image:   rt.Image,
			ImageID: cid,
		}, userID)
		if reqErr != nil {
			return false, "", reqErr
		}
		var status ImageStatusResponse
		code := resp.StatusCode
		_ = json.NewDecoder(io.LimitReader(resp.Body, 16<<10)).Decode(&status)
		resp.Body.Close()
		if code == http.StatusNotFound {
			return false, "", nil
		}
		if code != http.StatusOK {
			continue
		}
		if status.Ready && (strings.EqualFold(status.ImageID, cid) || status.ImageID == "") {
			return true, cid, nil
		}
	}
	return false, "", nil
}

func (s *Server) fetchDeviceModelsStatus(ctx context.Context, serial, userID, target, provider string, verify bool) (ArtifactStatus, map[string][]ArtifactFile, int64, error) {
	return s.fetchDeviceModelsStatusForVariant(ctx, serial, userID, target, provider, config.DefaultModelVariant, verify)
}

func (s *Server) fetchDeviceModelsStatusForVariant(ctx context.Context, serial, userID, target, provider, variant string, verify bool) (ArtifactStatus, map[string][]ArtifactFile, int64, error) {
	artifacts, total, err := s.manifests.ModelArtifactsForTargetAndVariant(target, provider, variant)
	if err != nil {
		return ArtifactStatus{}, nil, 0, err
	}
	var status ArtifactStatus
	client := s.client
	if verify {
		client = s.deploymentClient
	}
	err = s.postHostJSONWithClient(ctx, client, "/devices/"+url.PathEscape(serial)+"/artifacts/status", ArtifactStatusRequest{
		Namespace:    config.DeviceModelNamespace,
		Artifacts:    artifacts,
		VerifySHA256: verify,
	}, userID, &status)
	return status, artifacts, total, err
}

func missingBytesFromStatus(status ArtifactStatus, artifacts map[string][]ArtifactFile, total int64) int64 {
	if status.Ready {
		return 0
	}
	if len(status.Missing) == 0 {
		return total
	}
	missing := map[string]bool{}
	for _, m := range status.Missing {
		missing[filepath.ToSlash(filepath.Clean(m))] = true
	}
	var sum int64
	for role, files := range artifacts {
		for _, f := range files {
			if missing[role+"/"+f.Name] || missing[f.Name] {
				sum += f.Size
			}
		}
	}
	if sum == 0 {
		return total
	}
	return sum
}

func networkDriveRoot(userID string) (string, error) {
	userID = strings.TrimSpace(userID)
	if userID == "" || userID == "." || userID == ".." || filepath.Base(userID) != userID || strings.ContainsAny(userID, "/\\\x00\r\n") {
		return "", errors.New("用户身份无效")
	}
	base := strings.TrimSpace(os.Getenv("QWEN4_BF16_NETWORK_DRIVE_BASE"))
	if base == "" {
		base = "/lzcapp/run/mnt/home"
	}
	rel := strings.Trim(config.NetworkDriveDisplay, "/")
	return filepath.Join(base, rel), nil
}

func (s *Server) prepareAria2Artifacts(ctx context.Context, userID string, artifacts map[string][]ArtifactFile, onProgress func(ArtifactProgress)) error {
	if len(artifacts) == 0 {
		return nil
	}
	if err := s.requireAria2Downloader(ctx, userID); err != nil {
		return err
	}
	req := ArtifactPrepareRequest{
		Namespace:    config.ArtifactNamespace,
		StoragePath:  strings.Trim(config.NetworkDriveDisplay, "/"),
		Artifacts:    artifacts,
		VerifySHA256: true,
	}
	resp, err := s.doJSON(ctx, http.MethodPost, s.hostPath("/artifacts/prepare"), req, userID)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted && resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return hostResponseError(resp.Status, body)
	}
	var state ArtifactPrepareResponse
	if err := json.NewDecoder(resp.Body).Decode(&state); err != nil {
		return err
	}

	for {
		if onProgress != nil {
			p := ArtifactProgress{
				TotalFiles:          state.TotalFiles,
				CompletedFiles:      state.CompletedFiles,
				CurrentFile:         state.CurrentFile,
				CurrentFileIndex:    state.CurrentFileIndex,
				Progress:            state.Progress,
				Phase:               state.Phase,
				CurrentBytes:        state.CurrentBytes,
				TotalBytes:          state.TotalBytes,
				SpeedBytesPerSecond: state.SpeedBytesPerSecond,
				ETASeconds:          state.ETASeconds,
				Estimated:           state.Estimated,
				Message:             SanitizePublicText(state.Message),
				Files:               append([]ArtifactFileProgress(nil), state.Files...),
			}
			if p.Phase == "" {
				p.Phase = "downloading"
			}
			onProgress(p)
		}
		if state.Status == "succeeded" {
			return nil
		}
		if state.Status == "failed" || state.Status == "canceled" {
			msg := strings.TrimSpace(state.Error)
			if msg == "" {
				msg = strings.TrimSpace(state.Message)
			}
			if msg == "" {
				msg = "下载或校验模型制品失败"
			}
			if state.Aria2Log != "" {
				msg += "\n" + SanitizePublicText(state.Aria2Log)
			}
			return errors.New(SanitizePublicText(msg))
		}
		if strings.TrimSpace(state.JobID) == "" {
			return errors.New("主项目未返回下载任务 ID")
		}

		timer := time.NewTimer(time.Second)
		select {
		case <-ctx.Done():
			timer.Stop()
			cancelCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			r, _ := s.doJSON(cancelCtx, http.MethodPost, s.hostPath("/artifacts/prepare/"+url.PathEscape(state.JobID)+"/cancel"), nil, userID)
			if r != nil {
				r.Body.Close()
			}
			cancel()
			return ctx.Err()
		case <-timer.C:
		}

		pollResp, pollErr := s.doJSON(ctx, http.MethodGet, s.hostPath("/artifacts/prepare/"+url.PathEscape(state.JobID)), nil, userID)
		if pollErr != nil {
			return pollErr
		}
		var next ArtifactPrepareResponse
		code := pollResp.StatusCode
		if code != http.StatusOK {
			body, _ := io.ReadAll(io.LimitReader(pollResp.Body, 1<<20))
			pollResp.Body.Close()
			return hostResponseError(pollResp.Status, body)
		}
		err = json.NewDecoder(pollResp.Body).Decode(&next)
		pollResp.Body.Close()
		if err != nil {
			return err
		}
		state = next
	}
}

type uploadProgressReader struct {
	reader     io.Reader
	read       int64
	total      int64
	lastEmit   time.Time
	onProgress func(int64, int64)
}

func (r *uploadProgressReader) Read(buf []byte) (int, error) {
	n, err := r.reader.Read(buf)
	r.read += int64(n)
	if r.onProgress != nil && (err != nil || r.read == r.total || time.Since(r.lastEmit) >= time.Second) {
		r.onProgress(r.read, r.total)
		r.lastEmit = time.Now()
	}
	return n, err
}

func (s *Server) uploadModelArtifact(ctx context.Context, serialNumber, userID, driveRoot, role string, file ArtifactFile, onProgress func(int64, int64)) error {
	cleanRoot := filepath.Clean(driveRoot)
	wantRoot, err := networkDriveRoot(userID)
	if err != nil {
		return err
	}
	if cleanRoot != filepath.Clean(wantRoot) || filepath.Base(role) != role || filepath.Base(file.Name) != file.Name {
		return errors.New("模型制品路径无效")
	}
	filePath := filepath.Join(cleanRoot, role, file.Name)
	input, err := os.Open(filePath)
	if err != nil {
		altPath := filepath.Join(cleanRoot, file.Name)
		altInput, altErr := os.Open(altPath)
		if altErr != nil {
			return fmt.Errorf("打开网盘模型文件失败: %w", err)
		}
		input = altInput
	}
	defer input.Close()

	pr, pw := io.Pipe()
	mw := multipart.NewWriter(pw)
	ct := mw.FormDataContentType()
	prodDone := make(chan error, 1)

	go func() {
		fail := func(e error) {
			_ = pw.CloseWithError(e)
			prodDone <- e
		}
		for _, field := range []struct{ k, v string }{
			{"namespace", config.DeviceModelNamespace},
			{"role", role},
			{"name", file.Name},
			{"size", strconv.FormatInt(file.Size, 10)},
			{"sha256", file.SHA256},
		} {
			if err := mw.WriteField(field.k, field.v); err != nil {
				fail(err)
				return
			}
		}
		part, err := mw.CreateFormFile("file", file.Name)
		if err != nil {
			fail(err)
			return
		}
		tracked := &uploadProgressReader{reader: io.LimitReader(input, file.Size+1), total: file.Size, onProgress: onProgress}
		if _, err := io.Copy(part, tracked); err != nil {
			fail(err)
			return
		}
		if err := mw.Close(); err != nil {
			fail(err)
			return
		}
		if err := pw.Close(); err != nil {
			prodDone <- err
			return
		}
		prodDone <- nil
	}()

	resp, err := s.newRequestWithClient(ctx, s.deploymentClient, http.MethodPost,
		s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/artifacts/upload"), pr, ct, userID)
	if err != nil {
		_ = pr.CloseWithError(err)
		<-prodDone
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		_ = pr.Close()
		<-prodDone
		return hostResponseError(resp.Status, body)
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
	return <-prodDone
}

func (s *Server) loadRuntimeImage(ctx context.Context, serial, userID string, rt RuntimeTargetManifest, onProgress func(ArtifactProgress)) error {
	req := ImageLoadRequest{
		StoragePath:       strings.Trim(config.NetworkDriveDisplay, "/"),
		Image:             rt.Image,
		ImageID:           rt.ImageID,
		Name:              rt.Name,
		Size:              rt.Size,
		SHA256:            strings.ToLower(rt.SHA256),
		RequiredDiskBytes: rt.Size + rt.UnpackedSize + (4 << 30),
		Async:             true,
	}
	var state ImageLoadResponse
	if err := s.postHostJSONWithClient(ctx, s.deploymentClient, "/devices/"+url.PathEscape(serial)+"/images/load", req, userID, &state); err != nil {
		return err
	}
	for {
		if onProgress != nil {
			phase := state.Phase
			if phase == "" {
				phase = "transferring"
			}
			if state.Loaded || state.Reused || state.Status == "succeeded" {
				phase = "loading"
			}
			onProgress(ArtifactProgress{
				Phase:               phase,
				Progress:            state.Progress,
				CurrentBytes:        state.CurrentBytes,
				TotalBytes:          state.TotalBytes,
				SpeedBytesPerSecond: state.SpeedBytesPerSecond,
				ETASeconds:          state.ETASeconds,
				Estimated:           state.Estimated || phase == "loading",
				CurrentFile:         rt.Name,
				TotalFiles:          1,
				Message:             SanitizePublicText(state.Message),
				ImageLoaded:         state.Loaded || state.Reused || state.Status == "succeeded",
			})
		}
		if state.Loaded || state.Reused || state.Status == "succeeded" {
			return nil
		}
		if state.Status == "failed" || state.Status == "canceled" {
			msg := strings.TrimSpace(state.Error)
			if msg == "" {
				msg = strings.TrimSpace(state.Message)
			}
			if msg == "" {
				msg = "导入运行环境镜像失败"
			}
			return errors.New(SanitizePublicText(msg))
		}
		if strings.TrimSpace(state.JobID) == "" {
			return errors.New("主项目未返回镜像导入任务 ID")
		}

		timer := time.NewTimer(time.Second)
		select {
		case <-ctx.Done():
			timer.Stop()
			cancelCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			r, _ := s.doJSON(cancelCtx, http.MethodPost, s.hostPath("/devices/"+url.PathEscape(serial)+"/images/load/"+url.PathEscape(state.JobID)+"/cancel"), nil, userID)
			if r != nil {
				r.Body.Close()
			}
			cancel()
			return ctx.Err()
		case <-timer.C:
		}

		resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serial)+"/images/load/"+url.PathEscape(state.JobID)), nil, userID)
		if err != nil {
			return err
		}
		if resp.StatusCode != http.StatusOK {
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			resp.Body.Close()
			return hostResponseError(resp.Status, body)
		}
		err = json.NewDecoder(resp.Body).Decode(&state)
		resp.Body.Close()
		if err != nil {
			return err
		}
	}
}

func (s *Server) restoreWarmCache(ctx context.Context, serial, userID string, cache RuntimeCacheEntry) error {
	return s.restoreWarmCacheForService(ctx, serial, userID, config.DefaultServiceName, cache)
}

func (s *Server) restoreWarmCacheForService(ctx context.Context, serial, userID, serviceID string, cache RuntimeCacheEntry) error {
	serviceID = strings.TrimSpace(serviceID)
	if serviceID == "" {
		serviceID = config.DefaultServiceName
	}
	var resp CacheRestoreResponse
	err := s.postHostJSONWithClient(ctx, s.deploymentClient, "/devices/"+url.PathEscape(serial)+"/cache/restore", CacheRestoreRequest{
		StoragePath:        strings.Trim(config.NetworkDriveDisplay, "/"),
		ServiceID:          serviceID,
		Name:               cache.Name,
		Size:               cache.Size,
		SHA256:             strings.ToLower(cache.SHA256),
		Fingerprint:        strings.ToLower(cache.Fingerprint),
		RuntimeImageSHA256: strings.ToLower(cache.RuntimeImageSHA256),
	}, userID, &resp)
	if err != nil {
		return err
	}
	if !resp.Restored && !resp.Reused {
		return errors.New("主项目未确认预热缓存已恢复")
	}
	return nil
}

func (s *Server) hostSupportsCacheRestore(ctx context.Context, userID string) bool {
	probeCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	caps, err := s.fetchHostCapabilities(probeCtx, userID)
	if err != nil {
		return false
	}
	return caps.Capabilities["cacheRestore"]
}

func (s *Server) prepareTargetArtifacts(ctx context.Context, record DeploymentRecord, target string, settings deploymentSettings) (string, string, error) {
	rt, rtFile, err := s.manifests.RuntimeImageArtifactForTargetAndVariant(target, settings.ModelProvider, settings.ModelVariant)
	if err != nil {
		return "", "", err
	}

	modelStatus, artifacts, totalModelBytes, err := s.fetchDeviceModelsStatusForVariant(ctx, record.SerialNumber, record.UserID, target, settings.ModelProvider, settings.ModelVariant, true)
	if err != nil {
		return "", "", fmt.Errorf("检查设备模型文件失败: %w", err)
	}
	imageReady, _, err := s.deviceRuntimeImageReady(ctx, record.SerialNumber, record.UserID, rt)
	if err != nil {
		return "", "", fmt.Errorf("检查设备运行镜像失败: %w", err)
	}

	var (
		matchedCache *RuntimeCacheEntry
		cacheFile    *ArtifactFile
	)
	if s.hostSupportsCacheRestore(ctx, record.UserID) {
		matchedCache, cacheFile, err = s.manifests.MatchingWarmCache(target, settings.ModelProvider, rt, settings.ContextLength, settings.Concurrency)
		if err != nil {
			return "", "", err
		}
	}
	cacheDir := BuildCacheDirectoryName(target, rt, matchedCache, settings)

	if modelStatus.Ready && imageReady && matchedCache == nil {
		return modelStatus.Root, cacheDir, nil
	}

	prepareLockKey := "prepare:" + record.UserID
	unlock := s.acquireKeyedLock(ctx, prepareLockKey)
	if unlock == nil {
		return "", "", ctx.Err()
	}

	modelStatus, artifacts, totalModelBytes, err = s.fetchDeviceModelsStatusForVariant(ctx, record.SerialNumber, record.UserID, target, settings.ModelProvider, settings.ModelVariant, true)
	if err != nil {
		unlock()
		return "", "", err
	}
	imageReady, _, err = s.deviceRuntimeImageReady(ctx, record.SerialNumber, record.UserID, rt)
	if err != nil {
		unlock()
		return "", "", err
	}

	prepareMap := map[string][]ArtifactFile{}
	if !modelStatus.Ready {
		for role, files := range artifacts {
			prepareMap[role] = files
		}
	}
	if !imageReady {
		prepareMap["runtime-image"] = []ArtifactFile{rtFile}
	}
	if matchedCache != nil && cacheFile != nil {
		prepareMap["runtime-cache"] = []ArtifactFile{*cacheFile}
	}

	if len(prepareMap) > 0 {
		s.updateRecord(record.ID, func(rec *DeploymentRecord) {
			rec.Stage = "downloading"
			rec.Message = "准备并校验模型文件与运行归档（当前已有服务不受影响）"
			rec.Progress = progressDownloadStart
			rec.PhaseProgress = 0
		})
		if err := s.prepareAria2Artifacts(ctx, record.UserID, prepareMap, func(p ArtifactProgress) {
			s.updateRecord(record.ID, func(rec *DeploymentRecord) {
				stage := "downloading"
				if strings.EqualFold(p.Phase, "verifying") {
					stage = "verifying"
				}
				rec.Stage = stage
				if p.Message != "" {
					rec.Message = p.Message
				}
				rec.PhaseProgress = clampPct(p.Progress)
				if stage == "verifying" {
					rec.Progress = progressVerifyStart + rec.PhaseProgress*progressVerifySpan/100
				} else {
					rec.Progress = progressDownloadStart + rec.PhaseProgress*progressDownloadSpan/100
				}
				rec.CurrentBytes = p.CurrentBytes
				rec.TotalBytes = p.TotalBytes
				rec.SpeedBytesPerSecond = p.SpeedBytesPerSecond
				rec.ETASeconds = p.ETASeconds
				rec.Estimated = p.Estimated
				rec.CurrentFile = p.CurrentFile
				rec.TotalFiles = p.TotalFiles
				rec.CompletedFiles = p.CompletedFiles
				rec.CurrentFileIndex = p.CurrentFileIndex
				rec.Files = p.Files
			})
		}); err != nil {
			unlock()
			return "", "", err
		}
	}
	// Release the per-user network-drive lock immediately after Aria2 preparation so
	// device uploads, docker load, and service startup proceed in parallel across targets.
	unlock()

	if !modelStatus.Ready {
		driveRoot, err := networkDriveRoot(record.UserID)
		if err != nil {
			return "", "", err
		}
		missingSet := map[string]bool{}
		for _, m := range modelStatus.Missing {
			missingSet[filepath.ToSlash(filepath.Clean(m))] = true
		}
		roles := make([]string, 0, len(artifacts))
		for r := range artifacts {
			roles = append(roles, r)
		}
		sort.Strings(roles)

		var uploadedBytes int64
		for _, role := range roles {
			for _, f := range artifacts[role] {
				if len(missingSet) > 0 && !missingSet[role+"/"+f.Name] && !missingSet[f.Name] {
					uploadedBytes += f.Size
					continue
				}
				s.updateRecord(record.ID, func(rec *DeploymentRecord) {
					rec.Stage = "transferring"
					rec.Message = "网盘 → 算力舱：传输模型文件 " + f.Name
					rec.CurrentFile = f.Name
					rec.TotalBytes = totalModelBytes
				})
				base := uploadedBytes
				if err := s.uploadModelArtifact(ctx, record.SerialNumber, record.UserID, driveRoot, role, f, func(cur, _ int64) {
					s.updateRecord(record.ID, func(rec *DeploymentRecord) {
						pct := 0
						if totalModelBytes > 0 {
							pct = clampPct(int((base + cur) * 100 / totalModelBytes))
						}
						rec.Stage = "transferring"
						rec.PhaseProgress = pct
						rec.Progress = progressTransferStart + pct*progressTransferSpan/100
						rec.CurrentBytes = base + cur
						rec.TotalBytes = totalModelBytes
					})
				}); err != nil {
					return "", "", fmt.Errorf("传输模型文件 %s 失败: %w", f.Name, err)
				}
				uploadedBytes += f.Size
			}
		}
		modelStatus, _, _, err = s.fetchDeviceModelsStatusForVariant(ctx, record.SerialNumber, record.UserID, target, settings.ModelProvider, settings.ModelVariant, false)
		if err != nil {
			return "", "", err
		}
		if !modelStatus.Ready {
			return "", "", fmt.Errorf("模型文件传输后仍不完整: %s", strings.Join(modelStatus.Missing, ", "))
		}
	}

	if !imageReady {
		s.updateRecord(record.ID, func(rec *DeploymentRecord) {
			rec.Stage = "loading"
			rec.Message = "导入算力舱运行镜像"
			rec.Progress = progressImageLoadStart
			rec.PhaseProgress = 0
		})
		if err := s.loadRuntimeImage(ctx, record.SerialNumber, record.UserID, rt, func(p ArtifactProgress) {
			s.updateRecord(record.ID, func(rec *DeploymentRecord) {
				rec.Stage = "loading"
				rec.PhaseProgress = clampPct(p.Progress)
				rec.Progress = progressImageLoadStart + rec.PhaseProgress*progressImageLoadSpan/100
				rec.CurrentFile = p.CurrentFile
				rec.Estimated = p.Estimated
				if p.Message != "" {
					rec.Message = p.Message
				}
			})
		}); err != nil {
			return "", "", err
		}
	}

	if matchedCache != nil {
		s.updateRecord(record.ID, func(rec *DeploymentRecord) {
			rec.Stage = "restoring_cache"
			rec.Message = "恢复匹配 profile 的预热编译缓存"
			rec.Progress = progressCacheRestoreStart
			rec.PhaseProgress = 0
		})
		if err := s.restoreWarmCache(ctx, record.SerialNumber, record.UserID, *matchedCache); err != nil {
			return "", "", fmt.Errorf("恢复预热缓存失败: %w", err)
		}
	}

	return modelStatus.Root, cacheDir, nil
}

func (s *Server) preparePairArtifacts(ctx context.Context, record DeploymentRecord, target string, settings deploymentSettings, devices []Device) ([]string, string, error) {
	if len(devices) != config.RequiredDeviceCount {
		return nil, "", fmt.Errorf("双机部署需要 %d 台算力舱，当前为 %d 台", config.RequiredDeviceCount, len(devices))
	}
	rt, rtFile, err := s.manifests.RuntimeImageArtifactForTargetAndVariant(target, settings.ModelProvider, settings.ModelVariant)
	if err != nil {
		return nil, "", err
	}

	statuses := make([]ArtifactStatus, len(devices))
	artifactsList := make([]map[string][]ArtifactFile, len(devices))
	totalBytesList := make([]int64, len(devices))
	imageReady := make([]bool, len(devices))

	checkAllDevices := func() error {
		for i, dev := range devices {
			st, arts, tot, stErr := s.fetchDeviceModelsStatusForVariant(ctx, dev.SerialNumber, record.UserID, target, settings.ModelProvider, settings.ModelVariant, true)
			if stErr != nil {
				return fmt.Errorf("检查算力舱 %s 模型文件失败: %w", dev.NameOrSerial(), stErr)
			}
			rdy, _, imgErr := s.deviceRuntimeImageReady(ctx, dev.SerialNumber, record.UserID, rt)
			if imgErr != nil {
				return fmt.Errorf("检查算力舱 %s 运行镜像失败: %w", dev.NameOrSerial(), imgErr)
			}
			statuses[i] = st
			artifactsList[i] = arts
			totalBytesList[i] = tot
			imageReady[i] = rdy
		}
		return nil
	}

	if err := checkAllDevices(); err != nil {
		return nil, "", err
	}

	var (
		matchedCache *RuntimeCacheEntry
		cacheFile    *ArtifactFile
	)
	if s.hostSupportsCacheRestore(ctx, record.UserID) {
		matchedCache, cacheFile, err = s.manifests.MatchingWarmCache(target, settings.ModelProvider, rt, settings.ContextLength, settings.Concurrency)
		if err != nil {
			return nil, "", err
		}
	}
	cacheDir := BuildCacheDirectoryName(target, rt, matchedCache, settings)

	allReady := matchedCache == nil
	if allReady {
		for i := range devices {
			if !statuses[i].Ready || !imageReady[i] {
				allReady = false
				break
			}
		}
	}
	if allReady {
		return []string{statuses[0].Root, statuses[1].Root}, cacheDir, nil
	}

	prepareLockKey := "prepare:" + record.UserID
	unlock := s.acquireKeyedLock(ctx, prepareLockKey)
	if unlock == nil {
		return nil, "", ctx.Err()
	}

	if err := checkAllDevices(); err != nil {
		unlock()
		return nil, "", err
	}

	prepareMap := map[string][]ArtifactFile{}
	needModelDownload := false
	needImageDownload := false
	for i := range devices {
		if !statuses[i].Ready {
			needModelDownload = true
			for role, files := range artifactsList[i] {
				prepareMap[role] = files
			}
		}
		if !imageReady[i] {
			needImageDownload = true
		}
	}
	if needImageDownload {
		prepareMap["runtime-image"] = []ArtifactFile{rtFile}
	}
	if matchedCache != nil && cacheFile != nil {
		prepareMap["runtime-cache"] = []ArtifactFile{*cacheFile}
	}

	if len(prepareMap) > 0 && (needModelDownload || needImageDownload || (matchedCache != nil && cacheFile != nil)) {
		s.updateRecord(record.ID, func(rec *DeploymentRecord) {
			rec.Stage = "downloading"
			rec.Message = "准备并校验双机模型文件与运行归档（当前已有服务不受影响）"
			rec.Progress = progressDownloadStart
			rec.PhaseProgress = 0
		})
		if err := s.prepareAria2Artifacts(ctx, record.UserID, prepareMap, func(p ArtifactProgress) {
			s.updateRecord(record.ID, func(rec *DeploymentRecord) {
				stage := "downloading"
				if strings.EqualFold(p.Phase, "verifying") {
					stage = "verifying"
				}
				rec.Stage = stage
				if p.Message != "" {
					rec.Message = p.Message
				}
				rec.PhaseProgress = clampPct(p.Progress)
				if stage == "verifying" {
					rec.Progress = progressVerifyStart + rec.PhaseProgress*progressVerifySpan/100
				} else {
					rec.Progress = progressDownloadStart + rec.PhaseProgress*progressDownloadSpan/100
				}
				rec.CurrentBytes = p.CurrentBytes
				rec.TotalBytes = p.TotalBytes
				rec.SpeedBytesPerSecond = p.SpeedBytesPerSecond
				rec.ETASeconds = p.ETASeconds
				rec.Estimated = p.Estimated
				rec.CurrentFile = p.CurrentFile
				rec.TotalFiles = p.TotalFiles
				rec.CompletedFiles = p.CompletedFiles
				rec.CurrentFileIndex = p.CurrentFileIndex
				rec.Files = p.Files
			})
		}); err != nil {
			unlock()
			return nil, "", err
		}
	}
	unlock()

	var aggregateTransferTotal int64
	for i := range devices {
		if !statuses[i].Ready {
			aggregateTransferTotal += totalBytesList[i]
		}
	}
	var aggregateTransferredBase int64

	driveRoot, err := networkDriveRoot(record.UserID)
	if err != nil {
		return nil, "", err
	}

	for i, dev := range devices {
		if !statuses[i].Ready {
			missingSet := map[string]bool{}
			for _, m := range statuses[i].Missing {
				missingSet[filepath.ToSlash(filepath.Clean(m))] = true
			}
			roles := make([]string, 0, len(artifactsList[i]))
			for r := range artifactsList[i] {
				roles = append(roles, r)
			}
			sort.Strings(roles)

			for _, role := range roles {
				for _, f := range artifactsList[i][role] {
					if len(missingSet) > 0 && !missingSet[role+"/"+f.Name] && !missingSet[f.Name] {
						aggregateTransferredBase += f.Size
						continue
					}
					s.updateRecord(record.ID, func(rec *DeploymentRecord) {
						rec.Stage = "transferring"
						rec.Message = fmt.Sprintf("网盘 → %s：传输模型文件 %s", dev.NameOrSerial(), f.Name)
						rec.CurrentFile = f.Name
						rec.TotalBytes = aggregateTransferTotal
					})
					base := aggregateTransferredBase
					if err := s.uploadModelArtifact(ctx, dev.SerialNumber, record.UserID, driveRoot, role, f, func(cur, _ int64) {
						s.updateRecord(record.ID, func(rec *DeploymentRecord) {
							pct := 0
							if aggregateTransferTotal > 0 {
								pct = clampPct(int((base + cur) * 100 / aggregateTransferTotal))
							}
							rec.Stage = "transferring"
							rec.PhaseProgress = pct
							rec.Progress = progressTransferStart + pct*progressTransferSpan/100
							rec.CurrentBytes = base + cur
							rec.TotalBytes = aggregateTransferTotal
						})
					}); err != nil {
						return nil, "", fmt.Errorf("向 %s 传输模型文件 %s 失败: %w", dev.NameOrSerial(), f.Name, err)
					}
					aggregateTransferredBase += f.Size
				}
			}
			st, _, _, stErr := s.fetchDeviceModelsStatusForVariant(ctx, dev.SerialNumber, record.UserID, target, settings.ModelProvider, settings.ModelVariant, false)
			if stErr != nil {
				return nil, "", stErr
			}
			if !st.Ready {
				return nil, "", fmt.Errorf("算力舱 %s 模型文件传输后仍不完整: %s", dev.NameOrSerial(), strings.Join(st.Missing, ", "))
			}
			statuses[i] = st
		}
	}

	var imageNeedCount int
	for _, rdy := range imageReady {
		if !rdy {
			imageNeedCount++
		}
	}
	imageDoneCount := 0
	for i, dev := range devices {
		if !imageReady[i] {
			doneBefore := imageDoneCount
			s.updateRecord(record.ID, func(rec *DeploymentRecord) {
				rec.Stage = "loading"
				rec.Message = fmt.Sprintf("向 %s 导入算力舱运行镜像 (%d/%d)", dev.NameOrSerial(), doneBefore+1, imageNeedCount)
				rec.Progress = progressImageLoadStart + doneBefore*progressImageLoadSpan/maxInt(1, imageNeedCount)
				rec.PhaseProgress = clampPct(doneBefore * 100 / maxInt(1, imageNeedCount))
			})
			if err := s.loadRuntimeImage(ctx, dev.SerialNumber, record.UserID, rt, func(p ArtifactProgress) {
				s.updateRecord(record.ID, func(rec *DeploymentRecord) {
					rec.Stage = "loading"
					overallPhase := clampPct((doneBefore*100 + clampPct(p.Progress)) / maxInt(1, imageNeedCount))
					rec.PhaseProgress = overallPhase
					rec.Progress = progressImageLoadStart + overallPhase*progressImageLoadSpan/100
					rec.CurrentFile = p.CurrentFile
					rec.Estimated = p.Estimated
					if p.Message != "" {
						rec.Message = fmt.Sprintf("%s: %s", dev.NameOrSerial(), p.Message)
					}
				})
			}); err != nil {
				return nil, "", fmt.Errorf("算力舱 %s 导入运行镜像失败: %w", dev.NameOrSerial(), err)
			}
			imageDoneCount++
		}
	}

	if matchedCache != nil {
		for rank, dev := range devices {
			s.updateRecord(record.ID, func(rec *DeploymentRecord) {
				rec.Stage = "restoring_cache"
				rec.Message = fmt.Sprintf("在 %s 恢复匹配 profile 的预热编译缓存", dev.NameOrSerial())
				rec.Progress = progressCacheRestoreStart
				rec.PhaseProgress = 0
			})
			if err := s.restoreWarmCacheForService(ctx, dev.SerialNumber, record.UserID, serviceIDForRank(rank), *matchedCache); err != nil {
				return nil, "", fmt.Errorf("在 %s 恢复预热缓存失败: %w", dev.NameOrSerial(), err)
			}
		}
	}

	return []string{statuses[0].Root, statuses[1].Root}, cacheDir, nil
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func (s *Server) switchPairResourcesBeforeStart(ctx context.Context, record DeploymentRecord, target string, settings deploymentSettings, devices []Device) ([]memoryAssessment, error) {
	if len(devices) != config.RequiredDeviceCount {
		return nil, fmt.Errorf("双机部署需要 %d 台算力舱，当前为 %d 台", config.RequiredDeviceCount, len(devices))
	}
	serials := make([]string, len(devices))
	for i, dev := range devices {
		serials[i] = dev.SerialNumber
	}
	orderedSerials := dedupeAndSort(serials)
	unlocks := make([]func(), 0, len(orderedSerials))
	defer func() {
		for i := len(unlocks) - 1; i >= 0; i-- {
			unlocks[i]()
		}
	}()
	for _, serial := range orderedSerials {
		unlock := s.acquireDeviceSwitchLock(ctx, serial)
		if unlock == nil {
			return nil, ctx.Err()
		}
		unlocks = append(unlocks, unlock)
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	assessments := make([]memoryAssessment, len(devices))
	deviceStopIDs := make([][]string, len(devices))
	var anyStops bool

	approved := map[string]bool{}
	if record.StopProtected {
		for _, id := range record.ProtectedProcessIDs {
			if trimmed := strings.TrimSpace(id); trimmed != "" {
				approved[trimmed] = true
			}
		}
	}

	rt, _ := s.manifests.RuntimeTargetForTargetAndVariant(target, settings.ModelVariant)
	remainingDiskNeed := ComputeRequiredDiskBytes(true, 0, rt, nil)

	for i, dev := range devices {
		res, err := s.fetchDeviceResources(ctx, dev.SerialNumber, record.UserID)
		if err != nil {
			return nil, fmt.Errorf("启动前复核算力舱 %s 资源失败: %w", dev.NameOrSerial(), err)
		}
		procStatus, err := s.fetchProcessStatus(ctx, dev.SerialNumber, record.UserID)
		if err != nil {
			return nil, fmt.Errorf("启动前复核算力舱 %s 进程失败: %w", dev.NameOrSerial(), err)
		}
		if res.DiskAvailableKnown && res.DiskAvailableBytes < remainingDiskNeed {
			return nil, fmt.Errorf("启动前复核算力舱 %s 磁盘空间不足：剩余 %s，启动及编译缓存需至少 %s",
				dev.NameOrSerial(), formatBytesGiB(res.DiskAvailableBytes), formatBytesGiB(remainingDiskNeed))
		}

		assessment := assessMemoryAndProcessesForVariant(target, res, procStatus, settings.ContextLength, settings.ModelVariant, s.manifests)
		if assessment.totalCapacityInsufficient() {
			return assessments, fmt.Errorf("%s：%s", dev.NameOrSerial(), assessment.insufficientMemoryMessage())
		}

		stopIDs := append([]string(nil), assessment.ExistingStopIDs...)
		if len(stopIDs) > 0 && !record.StopExisting && !record.StopProtected {
			return assessments, fmt.Errorf("算力舱 %s 检测到已有同类实例运行，请确认停止后重试", dev.NameOrSerial())
		}

		if assessment.ShortfallBytes > 0 {
			if len(assessment.ProtectedStopIDs) == 0 {
				return assessments, fmt.Errorf("%s：%s", dev.NameOrSerial(), assessment.insufficientMemoryMessage())
			}
			for _, pid := range assessment.ProtectedStopIDs {
				if !approved[pid] {
					return assessments, fmt.Errorf("准备完成后在 %s 检测到未授权的冲突模型服务 (%s)，已保留已准备文件，请重新确认停止后启动或重试", dev.NameOrSerial(), pid)
				}
			}
			stopIDs = append(stopIDs, assessment.ProtectedStopIDs...)
		}

		stopIDs = dedupeAndSort(stopIDs)
		if len(stopIDs) == 0 && assessment.AvailableBytes < assessment.Budget.RequiredBytes {
			return assessments, fmt.Errorf("%s：%s", dev.NameOrSerial(), assessment.insufficientMemoryMessage())
		}
		assessments[i] = assessment
		deviceStopIDs[i] = stopIDs
		if len(stopIDs) > 0 {
			anyStops = true
		}
	}

	if !anyStops {
		return assessments, nil
	}

	if err := s.requireSelectiveProcessStop(ctx, record.UserID); err != nil {
		return assessments, err
	}

	s.updateRecord(record.ID, func(rec *DeploymentRecord) {
		rec.Stage = "stopping"
		rec.Message = "准备完成，正在停止双机冲突模型并等待内存释放"
		rec.Progress = progressStopStart
		rec.PhaseProgress = 0
	})

	for i, dev := range devices {
		stopIDs := deviceStopIDs[i]
		if len(stopIDs) == 0 {
			continue
		}
		if err := s.postHostJSONWithClient(ctx, s.stopClient, "/devices/"+url.PathEscape(dev.SerialNumber)+"/process/stop", ProcessStopRequest{PackageIDs: stopIDs}, record.UserID, nil); err != nil {
			return assessments, fmt.Errorf("在 %s 停止已授权冲突模型失败: %w", dev.NameOrSerial(), err)
		}
		releasedResources, err := s.waitForMemoryRelease(ctx, dev.SerialNumber, record.UserID, stopIDs, assessments[i].Budget.RequiredBytes)
		if err != nil {
			return assessments, fmt.Errorf("等待 %s 释放内存失败: %w", dev.NameOrSerial(), err)
		}
		assessments[i].Resources = releasedResources
		assessments[i].AvailableBytes = releasedResources.MemoryAvailableBytes
		assessments[i].ProjectedAvailableBytes = releasedResources.MemoryAvailableBytes
		assessments[i].ShortfallBytes = 0
	}

	return assessments, nil
}

func (s *Server) switchResourcesBeforeStart(ctx context.Context, record DeploymentRecord, target string, settings deploymentSettings) (memoryAssessment, error) {
	unlock := s.acquireDeviceSwitchLock(ctx, record.SerialNumber)
	if unlock == nil {
		return memoryAssessment{}, ctx.Err()
	}
	defer unlock()

	if err := ctx.Err(); err != nil {
		return memoryAssessment{}, err
	}

	res, err := s.fetchDeviceResources(ctx, record.SerialNumber, record.UserID)
	if err != nil {
		return memoryAssessment{}, fmt.Errorf("启动前复核算力舱资源失败: %w", err)
	}
	procStatus, err := s.fetchProcessStatus(ctx, record.SerialNumber, record.UserID)
	if err != nil {
		return memoryAssessment{}, fmt.Errorf("启动前复核算力舱进程失败: %w", err)
	}

	if res.DiskAvailableKnown {
		rt, _ := s.manifests.RuntimeTargetForTargetAndVariant(target, settings.ModelVariant)
		remainingDiskNeed := ComputeRequiredDiskBytes(true, 0, rt, nil)
		if res.DiskAvailableBytes < remainingDiskNeed {
			return memoryAssessment{}, fmt.Errorf("启动前复核算力舱磁盘空间不足：剩余 %s，启动及编译缓存需至少 %s",
				formatBytesGiB(res.DiskAvailableBytes), formatBytesGiB(remainingDiskNeed))
		}
	}

	assessment := assessMemoryAndProcessesForVariant(target, res, procStatus, settings.ContextLength, settings.ModelVariant, s.manifests)
	if assessment.totalCapacityInsufficient() {
		return assessment, errors.New(assessment.insufficientMemoryMessage())
	}

	stopIDs := append([]string(nil), assessment.ExistingStopIDs...)
	if len(stopIDs) > 0 && !record.StopExisting && !record.StopProtected {
		return assessment, errors.New("检测到当前已有同类实例运行，请确认停止后重试")
	}

	if assessment.ShortfallBytes > 0 {
		if len(assessment.ProtectedStopIDs) == 0 {
			return assessment, errors.New(assessment.insufficientMemoryMessage())
		}
		approved := map[string]bool{}
		if record.StopProtected {
			for _, id := range record.ProtectedProcessIDs {
				approved[strings.TrimSpace(id)] = true
			}
		}
		for _, pid := range assessment.ProtectedStopIDs {
			if !approved[pid] {
				return assessment, fmt.Errorf("准备完成后检测到未授权的冲突模型服务 (%s)，已保留已准备文件，请重新确认停止后启动或重试", pid)
			}
		}
		stopIDs = append(stopIDs, assessment.ProtectedStopIDs...)
	}

	stopIDs = dedupeAndSort(stopIDs)
	if len(stopIDs) == 0 {
		if assessment.AvailableBytes < assessment.Budget.RequiredBytes {
			return assessment, errors.New(assessment.insufficientMemoryMessage())
		}
		return assessment, nil
	}

	if err := s.requireSelectiveProcessStop(ctx, record.UserID); err != nil {
		return assessment, err
	}

	s.updateRecord(record.ID, func(rec *DeploymentRecord) {
		rec.Stage = "stopping"
		rec.Message = "准备完成，正在停止已确认的冲突模型并等待内存释放"
		rec.Progress = progressStopStart
		rec.PhaseProgress = 0
	})

	if err := s.postHostJSONWithClient(ctx, s.stopClient, "/devices/"+url.PathEscape(record.SerialNumber)+"/process/stop", ProcessStopRequest{PackageIDs: stopIDs}, record.UserID, nil); err != nil {
		return assessment, fmt.Errorf("停止已授权冲突模型失败: %w", err)
	}

	releasedResources, err := s.waitForMemoryRelease(ctx, record.SerialNumber, record.UserID, stopIDs, assessment.Budget.RequiredBytes)
	if err != nil {
		return assessment, err
	}
	assessment.Resources = releasedResources
	assessment.AvailableBytes = releasedResources.MemoryAvailableBytes
	assessment.ProjectedAvailableBytes = releasedResources.MemoryAvailableBytes
	assessment.ShortfallBytes = 0
	return assessment, nil
}

func (s *Server) waitForMemoryRelease(ctx context.Context, serial, userID string, stoppedIDs []string, requiredBytes int64) (HostDeviceResources, error) {
	waitCtx, cancel := context.WithTimeout(ctx, memoryReleaseTimeout)
	defer cancel()

	wantStop := map[string]bool{}
	for _, id := range stoppedIDs {
		wantStop[id] = true
	}

	var lastRes HostDeviceResources
	var lastProc HostProcessStatus
	var lastErr error
	for {
		proc, procErr := s.fetchProcessStatus(waitCtx, serial, userID)
		res, resErr := s.fetchDeviceResources(waitCtx, serial, userID)
		if procErr == nil {
			lastProc = proc
		} else {
			lastErr = procErr
		}
		if resErr == nil {
			lastRes = res
		} else {
			lastErr = resErr
		}

		if procErr == nil && resErr == nil {
			stillRunning := false
			for _, p := range proc.OllamaPs {
				if wantStop[strings.TrimSpace(p.PackageID)] {
					stillRunning = true
					break
				}
			}
			if !stillRunning {
				for sid := range proc.Services {
					if wantStop[strings.TrimSpace(sid)] {
						stillRunning = true
						break
					}
				}
			}
			avail := res.MemoryAvailableBytes
			if res.VRAMAvailableBytes > avail {
				avail = res.VRAMAvailableBytes
			}
			if !stillRunning && avail >= requiredBytes {
				return res, nil
			}
		}

		timer := time.NewTimer(memoryReleasePollInterval)
		select {
		case <-waitCtx.Done():
			timer.Stop()
			if errors.Is(ctx.Err(), context.Canceled) {
				return HostDeviceResources{}, ctx.Err()
			}
			var remaining []string
			for _, p := range lastProc.OllamaPs {
				if wantStop[strings.TrimSpace(p.PackageID)] {
					remaining = append(remaining, p.PackageID)
				}
			}
			for sid := range lastProc.Services {
				if wantStop[strings.TrimSpace(sid)] {
					remaining = append(remaining, sid)
				}
			}
			avail := lastRes.MemoryAvailableBytes
			if lastRes.VRAMAvailableBytes > avail {
				avail = lastRes.VRAMAvailableBytes
			}
			if len(remaining) > 0 {
				return HostDeviceResources{}, fmt.Errorf("等待冲突服务退出超时（残留: %s，最后错误: %v），未启动新推理服务", strings.Join(remaining, ","), lastErr)
			}
			return HostDeviceResources{}, fmt.Errorf("等待统一内存释放超时：当前可用 %s，至少需要 %s（最后错误: %v），未启动新推理服务",
				formatBytesGiB(avail), formatBytesGiB(requiredBytes), lastErr)
		case <-timer.C:
		}
	}
}

// registerServiceOwnership registers (serial, serviceId, userId, packageId) with
// AI Pod Host before stopping neighbor services or deploying containers.
// Legacy Host builds without this route (404) are tolerated cleanly unless the
// device itself is reported unbound.
func (s *Server) registerServiceOwnership(ctx context.Context, serialNumber, userID string) error {
	return s.registerServiceOwnershipForService(ctx, serialNumber, config.DefaultServiceName, userID)
}

func (s *Server) registerServiceOwnershipForService(ctx context.Context, serialNumber, serviceID, userID string) error {
	reqCtx, cancel := context.WithTimeout(ctx, ownershipRegisterTimeout)
	defer cancel()

	resp, err := s.doJSONWithClient(
		reqCtx,
		s.deploymentClient,
		http.MethodPost,
		s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/services/ownership"),
		ServiceOwnershipRequest{
			PackageID: config.PackageID,
			ServiceID: serviceID,
		},
		userID,
	)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode == http.StatusNotFound {
		if strings.Contains(strings.ToLower(string(body)), "device is not bound") {
			return hostResponseError(resp.Status, body)
		}
		return nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return hostResponseError(resp.Status, body)
	}

	var out ServiceOwnershipResponse
	if err := json.Unmarshal(body, &out); err != nil {
		return err
	}
	if !out.Registered {
		return errors.New("主项目未确认模型服务归属登记")
	}
	return nil
}

func (s *Server) stopPairServices(ctx context.Context, serials []string, userID string) error {
	if len(serials) == 0 {
		return nil
	}
	var errs []error
	for rank, serial := range serials {
		serial = strings.TrimSpace(serial)
		if serial == "" {
			continue
		}
		serviceID := config.DefaultServiceName
		if rank == 1 {
			serviceID = config.WorkerServiceName
		}
		if err := s.postHostJSONWithClient(ctx, s.stopClient, "/devices/"+url.PathEscape(serial)+"/process/stop", ProcessStopRequest{
			PackageIDs: []string{serviceID},
		}, userID, nil); err != nil {
			errs = append(errs, fmt.Errorf("停止 %s (%s) 失败: %w", serial, serviceID, err))
		}
	}
	return errors.Join(errs...)
}

func (s *Server) applyServiceProgress(recordID string, st HostServiceDeployStatus, started time.Time) {
	stage, msg, pct, phasePct := mapServicePhase(st, time.Since(started))
	s.updateRecord(recordID, func(rec *DeploymentRecord) {
		rec.Stage = stage
		rec.Message = msg
		rec.Progress = pct
		rec.PhaseProgress = phasePct
		rec.Estimated = st.Estimated || !st.AggregateProgress
	})
}

func (s *Server) stopPairServicesWithRetry(serials []string, userID string) error {
	backoffs := []time.Duration{0, time.Second, 2 * time.Second}
	var lastErr error
	for _, wait := range backoffs {
		if wait > 0 {
			time.Sleep(wait)
		}
		stopCtx, stopCancel := context.WithTimeout(context.Background(), processStopTimeout)
		lastErr = s.stopPairServices(stopCtx, serials, userID)
		stopCancel()
		if lastErr == nil || !isTransientHostError(lastErr) {
			return lastErr
		}
	}
	return lastErr
}

func (s *Server) hostSupportsAsyncDeploy(ctx context.Context, userID string) bool {
	probeCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	caps, err := s.fetchHostCapabilities(probeCtx, userID)
	if err != nil {
		return false
	}
	return caps.Capabilities["asyncServiceDeploy"]
}

func isTransientHostError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	var httpErr *hostHTTPError
	if errors.As(err, &httpErr) {
		switch httpErr.StatusCode {
		case http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
			return true
		default:
			return false
		}
	}
	var netErr net.Error
	if errors.As(err, &netErr) && (netErr.Timeout() || netErr.Temporary()) {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "eof") ||
		strings.Contains(msg, "connection refused") ||
		strings.Contains(msg, "connection reset") ||
		strings.Contains(msg, "broken pipe") ||
		strings.Contains(msg, "502 bad gateway") ||
		strings.Contains(msg, "503 service unavailable") ||
		strings.Contains(msg, "504 gateway timeout")
}

func (s *Server) submitAsyncDeployWithRetry(ctx context.Context, serial string, req DeployServiceRequest, userID string) (DeployServiceResponse, error) {
	backoffs := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second, 5 * time.Second, 5 * time.Second, 5 * time.Second, 5 * time.Second, 5 * time.Second}
	path := "/devices/" + url.PathEscape(serial) + "/services/deploy"
	var lastErr error
	for attempt := 0; attempt <= len(backoffs); attempt++ {
		var resp DeployServiceResponse
		err := s.postHostJSONWithClient(ctx, s.client, path, req, userID, &resp)
		if err == nil {
			if strings.TrimSpace(resp.DeployID) == "" {
				resp.DeployID = req.DeployID
			}
			return resp, nil
		}
		lastErr = err
		if !isTransientHostError(err) || attempt == len(backoffs) {
			return DeployServiceResponse{}, err
		}
		timer := time.NewTimer(backoffs[attempt])
		select {
		case <-ctx.Done():
			timer.Stop()
			return DeployServiceResponse{}, ctx.Err()
		case <-timer.C:
		}
	}
	return DeployServiceResponse{}, lastErr
}

func (s *Server) fetchServiceDeployProgress(ctx context.Context, serial, serviceID, userID string) (HostServiceDeployStatus, bool, error) {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serial)+"/services/progress?serviceId="+url.QueryEscape(serviceID)), nil, userID)
	if err != nil {
		return HostServiceDeployStatus{}, false, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return HostServiceDeployStatus{}, false, hostResponseErrorWithCode(resp.StatusCode, resp.Status, body)
	}
	var st HostServiceDeployStatus
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&st); err != nil {
		return HostServiceDeployStatus{}, false, err
	}
	return st, true, nil
}

func serviceDeployStatusRuntimeFailure(st HostServiceDeployStatus) error {
	if st.OOMKilled {
		return fmt.Errorf("容器发生 OOMKilled (state=%s, exitCode=%d)", st.State, st.ExitCode)
	}
	state := strings.ToLower(strings.TrimSpace(st.State))
	if state == "exited" || state == "dead" || state == "removing" || state == "notinstall" {
		return fmt.Errorf("容器未运行 (state=%s, exitCode=%d)", st.State, st.ExitCode)
	}
	if st.ExitCode != 0 {
		return fmt.Errorf("容器退出码非零 (state=%s, exitCode=%d)", st.State, st.ExitCode)
	}
	return nil
}

func newDeployAttemptID(recordID string) string {
	var raw [8]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return fmt.Sprintf("%s-%d", recordID, time.Now().UnixNano())
	}
	return recordID + "-" + hex.EncodeToString(raw[:])
}

func (s *Server) checkAsyncDeployProgressFailure(ctx context.Context, serial, serviceID, deployID, userID string, started time.Time) error {
	st, ok, err := s.fetchServiceDeployProgress(ctx, serial, serviceID, userID)
	if err != nil || !ok {
		return nil
	}
	if deployID != "" && st.DeployID != "" && st.DeployID != deployID {
		return nil
	}
	lowerStage := strings.ToLower(strings.TrimSpace(st.Stage))
	lowerStatus := strings.ToLower(strings.TrimSpace(st.Status))
	if lowerStage == "failed" || lowerStatus == "failed" || lowerStage == "canceled" || lowerStage == "cancelled" || lowerStatus == "canceled" || lowerStatus == "cancelled" {
		if deployID != "" && st.DeployID != deployID && st.FinishedAt > 0 && st.FinishedAt < started.Unix()-30 {
			return nil
		}
		msg := strings.TrimSpace(st.Error)
		if msg == "" {
			msg = strings.TrimSpace(st.Message)
		}
		if msg == "" {
			msg = "容器启动或模型加载失败"
		}
		return errors.New(SanitizePublicText(msg))
	}
	if (lowerStage == "completed" || lowerStage == "complete" || lowerStatus == "completed" || lowerStatus == "complete") &&
		((deployID != "" && st.DeployID == deployID) || (st.DeployID == "" && st.FinishedAt >= started.Unix()-2)) {
		if rtErr := serviceDeployStatusRuntimeFailure(st); rtErr != nil {
			return rtErr
		}
	}
	return nil
}

func (s *Server) waitAsyncServiceDeploy(
	ctx context.Context,
	record DeploymentRecord,
	serial, serviceID, deployID string,
	peerSerial, peerServiceID, peerDeployID string,
	started time.Time,
	seq *startupPhaseSequencer,
) error {
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()

	checkOnce := func() (done bool, err error) {
		if peerSerial != "" {
			if diag := s.checkAsyncDeployProgressFailure(ctx, peerSerial, peerServiceID, peerDeployID, record.UserID, started); diag != nil {
				return true, fmt.Errorf("Rank 1 工作节点异常: %w", diag)
			}
		}
		st, ok, fetchErr := s.fetchServiceDeployProgress(ctx, serial, serviceID, record.UserID)
		if fetchErr != nil || !ok {
			stage, msg, pct, phasePct := mapElapsedStartupPhase(time.Since(started))
			est := HostServiceDeployStatus{
				ServiceID:         serviceID,
				Stage:             stage,
				Status:            "estimated",
				Progress:          pct,
				AggregateProgress: true,
				PhaseProgress:     phasePct,
				Estimated:         true,
				Message:           msg,
			}
			if seq != nil {
				seq.Publish(est)
			} else {
				s.applyServiceProgress(record.ID, est, started)
			}
			return false, nil
		}
		if deployID != "" && st.DeployID != "" && st.DeployID != deployID {
			return false, nil
		}
		lowerStage := strings.ToLower(strings.TrimSpace(st.Stage))
		lowerStatus := strings.ToLower(strings.TrimSpace(st.Status))
		if lowerStage == "failed" || lowerStatus == "failed" || lowerStage == "canceled" || lowerStage == "cancelled" || lowerStatus == "canceled" || lowerStatus == "cancelled" {
			msg := strings.TrimSpace(st.Error)
			if msg == "" {
				msg = strings.TrimSpace(st.Message)
			}
			if msg == "" {
				msg = "容器启动或模型加载失败"
			}
			return true, errors.New(SanitizePublicText(msg))
		}
		isCompleted := lowerStage == "completed" || lowerStage == "complete" || lowerStatus == "completed" || lowerStatus == "complete"
		idMatched := (deployID != "" && st.DeployID == deployID) || (st.DeployID == "" && st.FinishedAt >= started.Unix()-2)
		if isCompleted && idMatched {
			if rtErr := serviceDeployStatusRuntimeFailure(st); rtErr != nil {
				return true, rtErr
			}
			return true, nil
		}
		if seq != nil {
			seq.Publish(st)
		} else {
			s.applyServiceProgress(record.ID, st, started)
		}
		return false, nil
	}

	if done, err := checkOnce(); done {
		return err
	}
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
			if done, err := checkOnce(); done {
				return err
			}
		}
	}
}

func (s *Server) deployPairAndWaitHealthy(ctx context.Context, record DeploymentRecord, devices []Device, primaryCompose, workerCompose []byte) error {
	if len(devices) != config.RequiredDeviceCount {
		return fmt.Errorf("双机启动需要 %d 台算力舱，当前为 %d 台", config.RequiredDeviceCount, len(devices))
	}
	startCtx, cancel := context.WithTimeout(ctx, serviceStartupTimeout)
	defer cancel()

	s.updateRecord(record.ID, func(rec *DeploymentRecord) {
		rec.Stage = "starting"
		rec.Message = "登记双机服务归属并拉起 Rank 1 工作容器"
		rec.Progress = progressServiceStart
		rec.PhaseProgress = 0
		rec.Estimated = true
	})

	if err := s.registerServiceOwnershipForService(startCtx, devices[1].SerialNumber, config.WorkerServiceName, record.UserID); err != nil {
		return err
	}
	if err := s.registerServiceOwnershipForService(startCtx, devices[0].SerialNumber, config.DefaultServiceName, record.UserID); err != nil {
		return err
	}

	useAsync := s.hostSupportsAsyncDeploy(startCtx, record.UserID)
	workerDeployID := ""
	primaryDeployID := ""
	if useAsync {
		attemptID := newDeployAttemptID(record.ID)
		workerDeployID = attemptID + "-r1"
		primaryDeployID = attemptID + "-r0"
	}

	pairSerials := []string{devices[0].SerialNumber, devices[1].SerialNumber}
	stopPairOnError := func() {
		_ = s.stopPairServicesWithRetry(pairSerials, record.UserID)
	}

	workerReq := DeployServiceRequest{
		ServiceID:      config.WorkerServiceName,
		OwnerPackageID: config.PackageID,
		Compose:        string(workerCompose),
		ForceRecreate:  false,
		DirOverWrite:   true,
		Async:          useAsync,
		DeployID:       workerDeployID,
	}
	if useAsync {
		startedWorker := time.Now()
		resp, workerErr := s.submitAsyncDeployWithRetry(startCtx, devices[1].SerialNumber, workerReq, record.UserID)
		if workerErr != nil {
			stopPairOnError()
			return errors.New(s.collectDeployFailureDiagnosticForService(devices[1].SerialNumber, config.WorkerServiceName, record.UserID, workerErr))
		}
		if resp.DeployID != "" {
			workerDeployID = resp.DeployID
		}
		if err := s.waitAsyncServiceDeploy(startCtx, record, devices[1].SerialNumber, config.WorkerServiceName, workerDeployID, "", "", "", startedWorker, nil); err != nil {
			stopPairOnError()
			return fmt.Errorf("Rank 1 工作节点异常: %w", err)
		}
	} else {
		workerErr := s.postHostJSONWithClient(startCtx, s.deploymentClient, "/devices/"+url.PathEscape(devices[1].SerialNumber)+"/services/deploy", workerReq, record.UserID, nil)
		if workerErr != nil {
			stopPairOnError()
			return errors.New(s.collectDeployFailureDiagnosticForService(devices[1].SerialNumber, config.WorkerServiceName, record.UserID, workerErr))
		}
	}

	started := time.Now()
	seq := newStartupPhaseSequencer(startCtx, func(st HostServiceDeployStatus) {
		s.applyServiceProgress(record.ID, st, started)
	})

	s.updateRecord(record.ID, func(rec *DeploymentRecord) {
		rec.Stage = "starting"
		rec.Message = "Rank 1 工作节点已提交，正在启动 Rank 0 主推理节点并等待双机就绪"
		rec.Progress = progressServiceStart
		rec.PhaseProgress = 15
		rec.Estimated = true
	})

	primaryReq := DeployServiceRequest{
		ServiceID:      config.DefaultServiceName,
		OwnerPackageID: config.PackageID,
		Compose:        string(primaryCompose),
		ForceRecreate:  false,
		DirOverWrite:   true,
		Async:          useAsync,
		DeployID:       primaryDeployID,
	}

	if useAsync {
		resp, err := s.submitAsyncDeployWithRetry(startCtx, devices[0].SerialNumber, primaryReq, record.UserID)
		if err != nil {
			stopPairOnError()
			return errors.New(s.collectDeployFailureDiagnosticForService(devices[0].SerialNumber, config.DefaultServiceName, record.UserID, err))
		}
		if resp.DeployID != "" {
			primaryDeployID = resp.DeployID
		}
		if err := s.waitAsyncServiceDeploy(startCtx, record, devices[0].SerialNumber, config.DefaultServiceName, primaryDeployID, devices[1].SerialNumber, config.WorkerServiceName, workerDeployID, started, seq); err != nil {
			stopPairOnError()
			return err
		}
	} else {
		done := make(chan error, 1)
		go func() {
			done <- s.postHostJSONWithClient(startCtx, s.deploymentClient, "/devices/"+url.PathEscape(devices[0].SerialNumber)+"/services/deploy", primaryReq, record.UserID, nil)
		}()

		ticker := time.NewTicker(time.Second)
		defer ticker.Stop()

	PairDeployLoop:
		for {
			select {
			case err := <-done:
				if err != nil {
					stopPairOnError()
					return errors.New(s.collectDeployFailureDiagnosticForService(devices[0].SerialNumber, config.DefaultServiceName, record.UserID, err))
				}
				break PairDeployLoop
			case <-ticker.C:
				if diag := s.checkFatalServiceProgressForService(startCtx, devices[1].SerialNumber, config.WorkerServiceName, record.UserID, started); diag != nil {
					stopPairOnError()
					return fmt.Errorf("Rank 1 工作节点异常: %w", diag)
				}
				s.pollServiceDeployProgressIntoSequencer(startCtx, devices[0].SerialNumber, config.DefaultServiceName, record.UserID, started, seq)
			case <-startCtx.Done():
				stopPairOnError()
				return startCtx.Err()
			}
		}
	}

	for {
		var h HealthResponse
		err := s.postHostJSON(startCtx, "/devices/"+url.PathEscape(devices[0].SerialNumber)+"/services/health", HealthRequest{
			Port: config.DefaultAPIPort,
			Path: "/v1/models",
		}, record.UserID, &h)
		if err == nil && h.Healthy && responseContainsPublicModel(h.Body) {
			seq.Finish()
			return nil
		}
		if useAsync {
			if diag := s.checkAsyncDeployProgressFailure(startCtx, devices[0].SerialNumber, config.DefaultServiceName, primaryDeployID, record.UserID, started); diag != nil {
				stopPairOnError()
				return diag
			}
			if diag := s.checkAsyncDeployProgressFailure(startCtx, devices[1].SerialNumber, config.WorkerServiceName, workerDeployID, record.UserID, started); diag != nil {
				stopPairOnError()
				return fmt.Errorf("Rank 1 工作节点异常: %w", diag)
			}
		} else {
			if diag := s.checkFatalServiceProgressForService(startCtx, devices[0].SerialNumber, config.DefaultServiceName, record.UserID, started); diag != nil {
				stopPairOnError()
				return diag
			}
			if diag := s.checkFatalServiceProgressForService(startCtx, devices[1].SerialNumber, config.WorkerServiceName, record.UserID, started); diag != nil {
				stopPairOnError()
				return fmt.Errorf("Rank 1 工作节点异常: %w", diag)
			}
		}
		s.pollServiceDeployProgressIntoSequencer(startCtx, devices[0].SerialNumber, config.DefaultServiceName, record.UserID, started, seq)

		timer := time.NewTimer(2 * time.Second)
		select {
		case <-startCtx.Done():
			timer.Stop()
			stopPairOnError()
			return errors.New(s.collectDeployFailureDiagnosticForService(devices[0].SerialNumber, config.DefaultServiceName, record.UserID, startCtx.Err()))
		case <-timer.C:
		}
	}
}

func (s *Server) pollServiceDeployProgressIntoSequencer(ctx context.Context, serial, serviceID, userID string, started time.Time, seq *startupPhaseSequencer) {
	if seq == nil {
		return
	}
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serial)+"/services/progress?serviceId="+url.QueryEscape(serviceID)), nil, userID)
	if err == nil {
		var st HostServiceDeployStatus
		code := resp.StatusCode
		decErr := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&st)
		resp.Body.Close()
		if code == http.StatusOK && decErr == nil {
			seq.Publish(st)
			return
		}
	}
	stage, msg, pct, phasePct := mapElapsedStartupPhase(time.Since(started))
	seq.Publish(HostServiceDeployStatus{
		ServiceID:         serviceID,
		Stage:             stage,
		Status:            "estimated",
		Progress:          pct,
		AggregateProgress: true,
		PhaseProgress:     phasePct,
		Estimated:         true,
		Message:           msg,
	})
}

func (s *Server) deployAndWaitHealthy(ctx context.Context, record DeploymentRecord, compose []byte) error {
	startCtx, cancel := context.WithTimeout(ctx, serviceStartupTimeout)
	defer cancel()

	s.updateRecord(record.ID, func(rec *DeploymentRecord) {
		rec.Stage = "starting"
		rec.Message = "提交模型服务并拉起容器"
		rec.Progress = progressServiceStart
		rec.PhaseProgress = 0
		rec.Estimated = true
	})

	if err := s.registerServiceOwnership(startCtx, record.SerialNumber, record.UserID); err != nil {
		return err
	}

	useAsync := s.hostSupportsAsyncDeploy(startCtx, record.UserID)
	deployID := ""
	if useAsync {
		deployID = newDeployAttemptID(record.ID) + "-s0"
	}

	deployReq := DeployServiceRequest{
		ServiceID:      config.DefaultServiceName,
		OwnerPackageID: config.PackageID,
		Compose:        string(compose),
		ForceRecreate:  false,
		DirOverWrite:   true,
		Async:          useAsync,
		DeployID:       deployID,
	}

	started := time.Now()
	if useAsync {
		resp, err := s.submitAsyncDeployWithRetry(startCtx, record.SerialNumber, deployReq, record.UserID)
		if err != nil {
			detail := s.collectDeployFailureDiagnostic(record.SerialNumber, record.UserID, err)
			return errors.New(detail)
		}
		if resp.DeployID != "" {
			deployID = resp.DeployID
		}
		if err := s.waitAsyncServiceDeploy(startCtx, record, record.SerialNumber, config.DefaultServiceName, deployID, "", "", "", started, nil); err != nil {
			return err
		}
	} else {
		done := make(chan error, 1)
		go func() {
			done <- s.postHostJSONWithClient(startCtx, s.deploymentClient, "/devices/"+url.PathEscape(record.SerialNumber)+"/services/deploy", deployReq, record.UserID, nil)
		}()

		ticker := time.NewTicker(time.Second)
		defer ticker.Stop()

	DeployWaitLoop:
		for {
			select {
			case err := <-done:
				if err != nil {
					detail := s.collectDeployFailureDiagnostic(record.SerialNumber, record.UserID, err)
					return errors.New(detail)
				}
				break DeployWaitLoop
			case <-ticker.C:
				s.pollServiceDeployProgress(startCtx, record, started)
			case <-startCtx.Done():
				return startCtx.Err()
			}
		}
	}

	for {
		var h HealthResponse
		err := s.postHostJSON(startCtx, "/devices/"+url.PathEscape(record.SerialNumber)+"/services/health", HealthRequest{
			Port: config.DefaultAPIPort,
			Path: "/v1/models",
		}, record.UserID, &h)
		if err == nil && h.Healthy && responseContainsPublicModel(h.Body) {
			return nil
		}
		if useAsync {
			if diag := s.checkAsyncDeployProgressFailure(startCtx, record.SerialNumber, config.DefaultServiceName, deployID, record.UserID, started); diag != nil {
				return diag
			}
		} else {
			if diag := s.checkFatalServiceProgress(startCtx, record.SerialNumber, record.UserID, started); diag != nil {
				return diag
			}
		}
		s.pollServiceDeployProgress(startCtx, record, started)

		timer := time.NewTimer(2 * time.Second)
		select {
		case <-startCtx.Done():
			timer.Stop()
			return errors.New(s.collectDeployFailureDiagnostic(record.SerialNumber, record.UserID, startCtx.Err()))
		case <-timer.C:
		}
	}
}

func responseContainsPublicModel(body string) bool {
	var payload struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if json.Unmarshal([]byte(body), &payload) != nil {
		return false
	}
	for _, m := range payload.Data {
		if m.ID == config.PublicModelID {
			return true
		}
	}
	return false
}

func (s *Server) pollServiceDeployProgress(ctx context.Context, record DeploymentRecord, started time.Time) {
	s.pollServiceDeployProgressForService(ctx, record, record.SerialNumber, config.DefaultServiceName, started)
}

func (s *Server) pollServiceDeployProgressForService(ctx context.Context, record DeploymentRecord, serial, serviceID string, started time.Time) {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serial)+"/services/progress?serviceId="+url.QueryEscape(serviceID)), nil, record.UserID)
	if err == nil {
		var st HostServiceDeployStatus
		code := resp.StatusCode
		decErr := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&st)
		resp.Body.Close()
		if code == http.StatusOK && decErr == nil {
			stage, msg, pct, phasePct := mapServicePhase(st, time.Since(started))
			s.updateRecord(record.ID, func(rec *DeploymentRecord) {
				rec.Stage = stage
				rec.Message = msg
				rec.Progress = pct
				rec.PhaseProgress = phasePct
				rec.Estimated = st.Estimated || !st.AggregateProgress
			})
			return
		}
	}
	stage, msg, pct, phasePct := mapElapsedStartupPhase(time.Since(started))
	s.updateRecord(record.ID, func(rec *DeploymentRecord) {
		rec.Stage = stage
		rec.Message = msg
		rec.Progress = pct
		rec.PhaseProgress = phasePct
		rec.Estimated = true
	})
}

func (s *Server) checkFatalServiceProgress(ctx context.Context, serial, userID string, started time.Time) error {
	return s.checkFatalServiceProgressForService(ctx, serial, config.DefaultServiceName, userID, started)
}

func (s *Server) checkFatalServiceProgressForService(ctx context.Context, serial, serviceID, userID string, started time.Time) error {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serial)+"/services/progress?serviceId="+url.QueryEscape(serviceID)), nil, userID)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	var st HostServiceDeployStatus
	if json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&st) != nil {
		return nil
	}
	lowerStage := strings.ToLower(strings.TrimSpace(st.Stage))
	lowerStatus := strings.ToLower(strings.TrimSpace(st.Status))
	if (lowerStage == "failed" || lowerStatus == "failed") && st.FinishedAt >= started.Unix()-30 {
		msg := strings.TrimSpace(st.Error)
		if msg == "" {
			msg = strings.TrimSpace(st.Message)
		}
		if msg == "" {
			msg = "容器启动或模型加载失败"
		}
		return errors.New(SanitizePublicText(msg))
	}
	return nil
}

func (s *Server) collectDeployFailureDiagnostic(serial, userID string, fallback error) string {
	return s.collectDeployFailureDiagnosticForService(serial, config.DefaultServiceName, userID, fallback)
}

func (s *Server) collectDeployFailureDiagnosticForService(serial, serviceID, userID string, fallback error) string {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serial)+"/services/progress?serviceId="+url.QueryEscape(serviceID)), nil, userID)
	if err == nil {
		var st HostServiceDeployStatus
		code := resp.StatusCode
		decErr := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&st)
		resp.Body.Close()
		if code == http.StatusOK && decErr == nil && strings.TrimSpace(st.Error) != "" {
			return SanitizePublicText(fmt.Sprintf("%s (state=%s health=%s)", st.Error, st.State, st.Health))
		}
	}
	if fallback != nil {
		return SanitizePublicText(fallback.Error())
	}
	return "模型服务启动失败"
}

func mapServicePhase(st HostServiceDeployStatus, elapsed time.Duration) (stage, msg string, pct, phasePct int) {
	lower := strings.ToLower(st.Stage + " " + st.Message + " " + st.CurrentLayer)
	switch {
	case strings.Contains(lower, "weight") || strings.Contains(lower, "safetensor") || st.Stage == "loading_weights":
		return "loading_weights", "加载模型权重", progressWeightsStart + clampPct(st.PhaseProgress)*progressWeightsSpan/100, clampPct(st.PhaseProgress)
	case strings.Contains(lower, "kv") || st.Stage == "initializing_kv":
		return "initializing_kv", "初始化 KV Cache", progressKVStart + clampPct(st.PhaseProgress)*progressKVSpan/100, clampPct(st.PhaseProgress)
	case strings.Contains(lower, "compile") || strings.Contains(lower, "triton") || strings.Contains(lower, "graph") || st.Stage == "compiling_kernels":
		return "compiling_kernels", "编译推理内核与图捕获", progressKernelStart + clampPct(st.PhaseProgress)*progressKernelSpan/100, clampPct(st.PhaseProgress)
	case st.Stage == "health_check" || st.Stage == "waiting" || strings.Contains(lower, "health"):
		return "health_check", "验证模型推理接口就绪", progressHealthStart, 50
	default:
		return mapElapsedStartupPhase(elapsed)
	}
}

func mapElapsedStartupPhase(elapsed time.Duration) (string, string, int, int) {
	sec := elapsed.Seconds()
	switch {
	case sec < 20:
		p := clampPct(int(sec / 20 * 100))
		return "starting", "启动模型容器", progressServiceStart + p*progressServiceStartSpan/100, p
	case sec < 90:
		p := clampPct(int((sec - 20) / 70 * 100))
		return "loading_weights", "加载模型权重", progressWeightsStart + p*progressWeightsSpan/100, p
	case sec < 150:
		p := clampPct(int((sec - 90) / 60 * 100))
		return "initializing_kv", "初始化 KV Cache", progressKVStart + p*progressKVSpan/100, p
	case sec < 240:
		p := clampPct(int((sec - 150) / 90 * 100))
		return "compiling_kernels", "编译 CUDA / Triton 内核", progressKernelStart + p*progressKernelSpan/100, p
	default:
		return "health_check", "等待模型服务通过健康检查", progressHealthStart, 50
	}
}

func clampPct(v int) int {
	if v < 0 {
		return 0
	}
	if v > 100 {
		return 100
	}
	return v
}

func dedupeAndSort(vals []string) []string {
	set := map[string]struct{}{}
	var out []string
	for _, v := range vals {
		v = strings.TrimSpace(v)
		if v == "" {
			continue
		}
		if _, ok := set[v]; !ok {
			set[v] = struct{}{}
			out = append(out, v)
		}
	}
	sort.Strings(out)
	return out
}

func validLANIP(ip string) bool {
	return net.ParseIP(strings.TrimSpace(ip)) != nil
}
