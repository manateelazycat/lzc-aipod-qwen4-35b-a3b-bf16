package lpk

import (
	"context"
	"strings"
	"sync"
	"time"
)

// startupPhaseMinVisible is deliberately longer than the model deployment
// page's two-second polling interval.  The host progress endpoint exposes one
// latest status (rather than an event stream), so a fast inference startup can
// otherwise overwrite loading_weights/initializing_kv before the browser ever
// observes them.
const startupPhaseMinVisible = 2500 * time.Millisecond

var startupPhaseOrder = []string{
	"starting",
	"loading_weights",
	"initializing_kv",
	"compiling_kernels",
	"health_check",
}

// startupPhaseSequencer serializes the opaque model-startup phases for the
// DeepSeek LPK. It only sequences the startup range; download, transfer, image
// import, and terminal error statuses are passed through immediately so their
// byte-accurate progress and cancellation behavior are unchanged.
type startupPhaseSequencer struct {
	ctx   context.Context
	dwell time.Duration
	emit  func(HostServiceDeployStatus)

	mu        sync.Mutex
	serviceID string
	lastStage string
	lastAt    time.Time
}

func newStartupPhaseSequencer(ctx context.Context, emit func(HostServiceDeployStatus)) *startupPhaseSequencer {
	return newStartupPhaseSequencerWithDwell(ctx, startupPhaseMinVisible, emit)
}

func newStartupPhaseSequencerWithDwell(ctx context.Context, dwell time.Duration, emit func(HostServiceDeployStatus)) *startupPhaseSequencer {
	if ctx == nil {
		ctx = context.Background()
	}
	if dwell < 0 {
		dwell = 0
	}
	return &startupPhaseSequencer{ctx: ctx, dwell: dwell, emit: emit}
}

// Publish emits status in startup order.  When the host jumps over one or
// more phases, synthetic estimated markers are inserted and held for at least
// startupPhaseMinVisible before the next phase is published.  This makes the
// phase labels observable by a two-second polling client while retaining the
// actual host status/progress for the phase that is currently running.
func (s *startupPhaseSequencer) Publish(status HostServiceDeployStatus) {
	if s == nil || s.emit == nil {
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if status.ServiceID != "" {
		s.serviceID = status.ServiceID
	}
	stage := sequencedStartupStage(status)
	if startupStageRank(stage) == 0 {
		// Pulling/importing and terminal failures are not part of the startup
		// timeline.  Do not let them alter lastStage, so a stale host response
		// cannot make a later startup phase appear to move backwards.
		s.emit(status)
		return
	}

	s.publishStartup(status, stage)
}

func (s *startupPhaseSequencer) publishStartup(status HostServiceDeployStatus, stage string) {
	targetRank := startupStageRank(stage)
	previousRank := startupStageRank(s.lastStage)

	if previousRank > 0 && targetRank < previousRank {
		// A slower polling request can return an older coarse phase after a log
		// observer has already advanced the deployment.  Ignore that stale
		// status rather than relabeling the record backwards.
		return
	}

	if previousRank == 0 {
		// If the first observable host event is already in a later phase, emit
		// every preceding marker as well.  This covers a fast local-image path
		// where the first poll sees health_check or completed directly.
		for rank := 1; rank < targetRank; rank++ {
			if !s.waitForMinimumDwell() {
				return
			}
			s.emitSynthetic(startupPhaseOrder[rank-1], status)
		}
		if !s.waitForMinimumDwell() {
			return
		}
		s.emitCurrent(status, stage)
		return
	}

	if targetRank == previousRank {
		// Progress updates within one phase should not restart the dwell clock;
		// otherwise a one-second poll would indefinitely postpone the next phase.
		s.emit(status)
		return
	}

	for rank := previousRank + 1; rank < targetRank; rank++ {
		if !s.waitForMinimumDwell() {
			return
		}
		s.emitSynthetic(startupPhaseOrder[rank-1], status)
	}
	if !s.waitForMinimumDwell() {
		return
	}
	s.emitCurrent(status, stage)
}

// Finish makes the health-check phase observable before the caller marks the
// deployment successful.  If health_check was already emitted this is just a
// normal same-phase progress update.
func (s *startupPhaseSequencer) Finish() bool {
	if s == nil || s.emit == nil {
		return true
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	status := startupPhaseStatus("health_check", 100)
	status.ServiceID = s.serviceID
	stage := sequencedStartupStage(status)
	s.publishStartup(status, stage)
	return s.waitForMinimumDwell()
}

func (s *startupPhaseSequencer) waitForMinimumDwell() bool {
	if s.lastAt.IsZero() {
		return true
	}
	remaining := s.dwell - time.Since(s.lastAt)
	if remaining <= 0 {
		return true
	}
	timer := time.NewTimer(remaining)
	defer timer.Stop()
	select {
	case <-s.ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func (s *startupPhaseSequencer) emitSynthetic(stage string, source HostServiceDeployStatus) {
	local := 1
	if stage == "starting" {
		local = 0
	}
	s.emitCurrent(startupPhaseStatusFrom(stage, local, source), stage)
}

func (s *startupPhaseSequencer) emitCurrent(status HostServiceDeployStatus, stage string) {
	status.Stage = stage
	if status.ServiceID == "" {
		status.ServiceID = s.serviceID
	}
	s.emit(status)
	s.lastStage = stage
	s.lastAt = time.Now()
}

func sequencedStartupStage(status HostServiceDeployStatus) string {
	stage := startupStageName(status.Stage)
	if stage != "" {
		return stage
	}
	state := strings.ToLower(strings.TrimSpace(status.Status))
	if state == "failed" || state == "error" || state == "canceled" || state == "cancelled" {
		return ""
	}
	switch strings.ToLower(strings.TrimSpace(status.Stage)) {
	case "failed", "error", "canceled", "cancelled":
		return ""
	case "completed", "complete", "ready", "succeeded":
		return "health_check"
	case "waiting":
		return "health_check"
	}
	if state == "complete" || state == "completed" || state == "succeeded" {
		return "health_check"
	}
	lower := strings.ToLower(strings.TrimSpace(status.Message + " " + status.CurrentLayer))
	return explicitServiceStartupPhase(status.Stage, lower)
}

func startupStageName(stage string) string {
	switch strings.ToLower(strings.TrimSpace(stage)) {
	case "starting", "loading_weights", "initializing_kv", "compiling_kernels", "health_check":
		return strings.ToLower(strings.TrimSpace(stage))
	default:
		return ""
	}
}

func startupStageRank(stage string) int {
	for index, candidate := range startupPhaseOrder {
		if candidate == stage {
			return index + 1
		}
	}
	return 0
}

func startupPhaseStatus(stage string, local int) HostServiceDeployStatus {
	return startupPhaseStatusFrom(stage, local, HostServiceDeployStatus{})
}

func startupPhaseStatusFrom(stage string, local int, source HostServiceDeployStatus) HostServiceDeployStatus {
	base, span := progressServiceStart, progressServiceStartSpan
	message := "启动AI模型"
	switch stage {
	case "loading_weights":
		base, span, message = progressWeightsStart, progressWeightsSpan, "加载AI模型权重"
	case "initializing_kv":
		base, span, message = progressKVStart, progressKVSpan, "初始化 KV Cache"
	case "compiling_kernels":
		base, span, message = progressKernelStart, progressKernelSpan, "编译 CUDA 内核"
	case "health_check":
		base, span, message = progressHealthStart, progressHealthSpan, "等待模型服务健康检查"
	}
	if local < 0 {
		local = 0
	}
	if local > 100 {
		local = 100
	}
	progress := progressRange(base, span, local)
	if progress >= 100 {
		progress = 99
	}
	return HostServiceDeployStatus{
		ServiceID:         source.ServiceID,
		Stage:             stage,
		Status:            "estimated",
		Progress:          progress,
		AggregateProgress: true,
		PhaseProgress:     local,
		Estimated:         true,
		Message:           message,
		StartedAt:         source.StartedAt,
	}
}

func progressRange(start, span, local int) int {
	if span <= 0 {
		return clampPct(start)
	}
	return clampPct(start + clampPct(local)*span/100)
}

func explicitServiceStartupPhase(stage, lower string) string {
	switch strings.ToLower(strings.TrimSpace(stage)) {
	case "downloading_model", "verifying_model", "loading_weights", "initializing_kv", "compiling_kernels", "health_check":
		return strings.ToLower(strings.TrimSpace(stage))
	}
	switch {
	case strings.Contains(lower, "weight") || strings.Contains(lower, "safetensor") || strings.Contains(lower, "checkpoint"):
		return "loading_weights"
	case strings.Contains(lower, "kv") || strings.Contains(lower, "cache"):
		return "initializing_kv"
	case strings.Contains(lower, "compile") || strings.Contains(lower, "triton") || strings.Contains(lower, "flashinfer") || strings.Contains(lower, "cuda") || strings.Contains(lower, "graph"):
		return "compiling_kernels"
	default:
		return ""
	}
}
