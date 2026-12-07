package lpk

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	_ "embed"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/netip"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"qwen4-bf16-deployer/internal/config"
)

//go:embed network_helper.py
var networkHelper []byte

const (
	networkTimeout   = 150 * time.Second
	opticalTargetMTU = 8966
)

var errOpticalDiscoveryPending = errors.New("光口配对尚未稳定")

type opticalDiscoveryTiming struct {
	minimum, timeout, stable, poll time.Duration
}

var opticalDiscoveryWait = opticalDiscoveryTiming{6 * time.Second, 20 * time.Second, time.Second, 300 * time.Millisecond}

type opticalInterface struct {
	Name      string   `json:"name"`
	MAC       string   `json:"mac"`
	MTU       int      `json:"mtu"`
	Up        bool     `json:"up"`
	Carrier   bool     `json:"carrier"`
	Addresses []string `json:"addresses"`
}

type opticalRoute struct {
	Network   string `json:"network"`
	Interface string `json:"interface"`
}

type opticalPeer struct {
	Interface     string `json:"interface"`
	PeerInterface string `json:"peerInterface"`
	PeerMAC       string `json:"peerMac"`
	PeerPort      int    `json:"peerPort"`
}

type opticalPlan struct {
	Interface     string `json:"interface"`
	PeerInterface string `json:"peerInterface"`
	LocalCIDR     string `json:"localCIDR"`
	PeerIP        string `json:"peerIP"`
	PeerPort      int    `json:"peerPort"`
	MTU           int    `json:"mtu"`
	TCPVerified   bool   `json:"tcpVerified,omitempty"`
	DirectRoute   bool   `json:"directRoute,omitempty"`
}

type opticalSnapshot struct {
	OK                bool               `json:"ok"`
	Error             string             `json:"error"`
	Serial            string             `json:"serial"`
	Interfaces        []opticalInterface `json:"interfaces"`
	Routes            []opticalRoute     `json:"routes"`
	Peers             []opticalPeer      `json:"peers"`
	Verified          []opticalPlan      `json:"verified"`
	Plan              []opticalPlan      `json:"plan"`
	DiscoveryErrors   map[string]string  `json:"discoveryErrors"`
	DriverSignature   string             `json:"driverSignature"`
	HardwareSignature string             `json:"hardwareSignature"`
	TMRReady          bool               `json:"tmrReady"`
}

// Adapted from GLM network repair (41c56da); require four native TCP rails.
type opticalNetwork struct {
	LocalIPs           [2][]string
	PeerIPs            [2][]string
	ManagementIP       string
	Interfaces         [2]string
	Master             string
	Rails              int
	PromptRails        string
	DriverSignatures   [2]string
	HardwareSignatures [2]string
	TMRReady           bool
}

func opticalName(name string) bool {
	return name == "mgbe0_0" || name == "mgbe1_0" || name == "mgbe2_0" || name == "mgbe3_0"
}

func opticalLinks(snapshot opticalSnapshot, managementIP string) map[string]opticalInterface {
	excluded := map[string]bool{}
	for _, route := range snapshot.Routes {
		if route.Network == "0.0.0.0/0" {
			excluded[route.Interface] = true
		}
	}
	for _, link := range snapshot.Interfaces {
		for _, cidr := range link.Addresses {
			if prefix, err := netip.ParsePrefix(cidr); err == nil && prefix.Addr().String() == managementIP {
				excluded[link.Name] = true
			}
		}
	}
	result := map[string]opticalInterface{}
	for _, link := range snapshot.Interfaces {
		if opticalName(link.Name) && !excluded[link.Name] {
			result[link.Name] = link
		}
	}
	return result
}

func prefixesOverlap(a, b netip.Prefix) bool { return a.Contains(b.Addr()) || b.Contains(a.Addr()) }

func opticalSubnetFree(prefix netip.Prefix, snapshots [2]opticalSnapshot, names [2]string) bool {
	for rank, snapshot := range snapshots {
		for _, link := range snapshot.Interfaces {
			if link.Name == names[rank] {
				continue
			}
			for _, cidr := range link.Addresses {
				other, err := netip.ParsePrefix(cidr)
				if err == nil && prefixesOverlap(prefix, other.Masked()) {
					return false
				}
			}
		}
		for _, route := range snapshot.Routes {
			other, err := netip.ParsePrefix(route.Network)
			if err == nil && other.Bits() > 0 && route.Interface != names[rank] && prefixesOverlap(prefix, other.Masked()) {
				return false
			}
		}
	}
	return true
}

func usableOpticalAddress(prefix netip.Prefix) bool {
	a := prefix.Addr()
	if !a.Is4() || !a.IsPrivate() || prefix.Bits() < 8 || prefix.Bits() > 30 {
		return false
	}
	masked := prefix.Masked().Addr().As4()
	end := masked
	for bit := prefix.Bits(); bit < 32; bit++ {
		end[bit/8] |= byte(1 << (7 - bit%8))
	}
	return a != prefix.Masked().Addr() && a != netip.AddrFrom4(end)
}

func canonicalizeSwitchedOpticalPeers(peers0, peers1 []opticalPeer, links [2]map[string]opticalInterface) ([]opticalPeer, []opticalPeer) {
	count0, count1 := map[string]int{}, map[string]int{}
	hasMulti := false
	for _, p := range peers0 {
		count0[p.Interface]++
		if count0[p.Interface] > 1 {
			hasMulti = true
		}
	}
	for _, p := range peers1 {
		count1[p.Interface]++
		if count1[p.Interface] > 1 {
			hasMulti = true
		}
	}
	if !hasMulti {
		return peers0, peers1
	}
	for _, p := range peers0 {
		a, okA := links[0][p.Interface]
		b, okB := links[1][p.PeerInterface]
		if !okA || !okB || !strings.EqualFold(p.PeerMAC, b.MAC) {
			return peers0, peers1
		}
		recip := false
		for _, r := range peers1 {
			if r.Interface == p.PeerInterface && r.PeerInterface == p.Interface && strings.EqualFold(r.PeerMAC, a.MAC) {
				recip = true
				break
			}
		}
		if !recip {
			return peers0, peers1
		}
	}
	for _, r := range peers1 {
		b, okB := links[1][r.Interface]
		a, okA := links[0][r.PeerInterface]
		if !okA || !okB || !strings.EqualFold(r.PeerMAC, a.MAC) {
			return peers0, peers1
		}
		recip := false
		for _, p := range peers0 {
			if p.Interface == r.PeerInterface && p.PeerInterface == r.Interface && strings.EqualFold(p.PeerMAC, b.MAC) {
				recip = true
				break
			}
		}
		if !recip {
			return peers0, peers1
		}
	}
	for _, rail := range []string{"mgbe0_0", "mgbe1_0", "mgbe2_0", "mgbe3_0"} {
		f0, f1 := false, false
		for _, p := range peers0 {
			if p.Interface == rail && p.PeerInterface == rail {
				f0 = true
				break
			}
		}
		for _, r := range peers1 {
			if r.Interface == rail && r.PeerInterface == rail {
				f1 = true
				break
			}
		}
		if !f0 || !f1 {
			return peers0, peers1
		}
	}
	var out0, out1 []opticalPeer
	for _, p := range peers0 {
		if p.Interface == p.PeerInterface {
			out0 = append(out0, p)
		}
	}
	for _, r := range peers1 {
		if r.Interface == r.PeerInterface {
			out1 = append(out1, r)
		}
	}
	return out0, out1
}

// Plan from actual signed layer-2 pairings, never assumed port numbers or LAN IPs.
// Preserve existing usable subnets (including /30); allocate only when needed.
func planOpticalNetwork(snapshots [2]opticalSnapshot, devices []Device) ([2][]opticalPlan, error) {
	var plans [2][]opticalPlan
	if len(devices) != 2 {
		return plans, errors.New("双机光口检查缺少设备信息")
	}
	links := [2]map[string]opticalInterface{opticalLinks(snapshots[0], devices[0].IP), opticalLinks(snapshots[1], devices[1].IP)}
	rawPeers0, peers1 := canonicalizeSwitchedOpticalPeers(snapshots[0].Peers, snapshots[1].Peers, links)
	peers := append([]opticalPeer(nil), rawPeers0...)
	sort.Slice(peers, func(i, j int) bool { return peers[i].Interface < peers[j].Interface })
	seen := [2]map[string]bool{{}, {}}
	used := []netip.Prefix{}
	for _, peer := range peers {
		a, okA := links[0][peer.Interface]
		b, okB := links[1][peer.PeerInterface]
		if !okA || !okB || !a.Up || !b.Up || !a.Carrier || !b.Carrier {
			continue
		}
		matches, reverse := 0, 0
		var reversePeer opticalPeer
		for _, row := range peers {
			if row.Interface == a.Name {
				matches++
			}
		}
		for _, row := range peers1 {
			if row.Interface == b.Name {
				reverse++
				reversePeer = row
			}
		}
		if matches > 1 || reverse > 1 || seen[0][a.Name] || seen[1][b.Name] {
			return plans, fmt.Errorf("%w: 光口存在多对端或不明确的接线，无法自动配置", errOpticalDiscoveryPending)
		}
		if reverse != 1 {
			return plans, fmt.Errorf("%w: 光口双向探测结果不完整", errOpticalDiscoveryPending)
		}
		if reversePeer.PeerInterface != a.Name {
			return plans, fmt.Errorf("%w: 光口探测结果不一致", errOpticalDiscoveryPending)
		}
		if peer.PeerMAC != b.MAC || reversePeer.PeerMAC != a.MAC {
			return plans, fmt.Errorf("%w: 光口 MAC 已变化，等待重新发现对端", errOpticalDiscoveryPending)
		}
		seen[0][a.Name], seen[1][b.Name] = true, true
		names := [2]string{a.Name, b.Name}
		available := func(prefix netip.Prefix) bool {
			if !opticalSubnetFree(prefix, snapshots, names) {
				return false
			}
			for _, other := range used {
				if prefixesOverlap(prefix, other) {
					return false
				}
			}
			return true
		}
		var pair [2]netip.Prefix
		// NCCL and the bundled four-rail runtime select the primary IPv4.
		// Preserve that address; adding an unrelated secondary would pass our
		// probe but leave inference using the original, broken primary address.
		for _, left := range a.Addresses[:min(len(a.Addresses), 1)] {
			pa, err := netip.ParsePrefix(left)
			if err != nil || !usableOpticalAddress(pa) || !available(pa.Masked()) {
				continue
			}
			for _, right := range b.Addresses[:min(len(b.Addresses), 1)] {
				pb, err := netip.ParsePrefix(right)
				if err == nil && usableOpticalAddress(pb) && pa.Masked() == pb.Masked() && pa.Addr() != pb.Addr() {
					pair = [2]netip.Prefix{pa, pb}
					break
				}
			}
			if pair[0].IsValid() {
				break
			}
		}
		// Configured primary addresses on different subnets can communicate
		// over explicit on-link /32 routes, without replacing either address.
		if !pair[0].IsValid() && len(a.Addresses) > 0 && len(b.Addresses) > 0 {
			pa, ea := netip.ParsePrefix(a.Addresses[0])
			pb, eb := netip.ParsePrefix(b.Addresses[0])
			if ea != nil || eb != nil || !usableOpticalAddress(pa) || !usableOpticalAddress(pb) || pa.Addr() == pb.Addr() || !available(pa.Masked()) || !available(pb.Masked()) {
				return plans, errors.New("光口现有主 IPv4 存在冲突，无法在保留现有网络的情况下自动修复")
			}
			pair = [2]netip.Prefix{pa, pb}
		}
		// Only one side configured: fill its peer from the same existing subnet.
		if !pair[0].IsValid() {
			for rank, link := range [2]opticalInterface{a, b} {
				for _, cidr := range link.Addresses[:min(len(link.Addresses), 1)] {
					p, err := netip.ParsePrefix(cidr)
					if err != nil || !usableOpticalAddress(p) || !available(p.Masked()) {
						continue
					}
					candidate := p.Masked().Addr().Next()
					if candidate == p.Addr() {
						candidate = candidate.Next()
					}
					other := netip.PrefixFrom(candidate, p.Bits())
					if usableOpticalAddress(other) && p.Masked().Contains(candidate) {
						pair[rank], pair[1-rank] = p, other
						break
					}
				}
				if pair[0].IsValid() {
					break
				}
			}
		}
		if !pair[0].IsValid() {
			if len(a.Addresses) != 0 || len(b.Addresses) != 0 {
				return plans, errors.New("光口现有主 IPv4 无法用于双机通信，自动修复不会覆盖该地址")
			}
			// Deterministic per-device-pair candidates, checked against both hosts.
			hash := sha256.Sum256([]byte(devices[0].SerialNumber + "\n" + devices[1].SerialNumber))
			for offset := 0; offset < 4864; offset++ {
				third := byte((int(hash[0]) + offset) % 256)
				base := [4]byte{10, byte(240 + offset/256), third, 0}
				if offset >= 512 && offset < 4608 {
					base = [4]byte{172, byte(16 + (offset-512)/256), third, 0}
				} else if offset >= 4608 {
					base = [4]byte{192, 168, third, 0}
				}
				prefix := netip.PrefixFrom(netip.AddrFrom4(base), 24)
				if available(prefix) {
					base[3] = 1
					pair[0] = netip.PrefixFrom(netip.AddrFrom4(base), 24)
					base[3] = 2
					pair[1] = netip.PrefixFrom(netip.AddrFrom4(base), 24)
					break
				}
			}
		}
		if !pair[0].IsValid() {
			return plans, errors.New("找不到与两台现有网络均不冲突的光口网段")
		}
		used = append(used, pair[0].Masked())
		if pair[0].Masked() != pair[1].Masked() {
			used = append(used, pair[1].Masked())
		}
		mtu := min(a.MTU, b.MTU, 9000)
		if mtu <= 0 {
			return plans, fmt.Errorf("无法读取光口 %s/%s 的 MTU（两端 %d/%d）", a.Name, b.Name, a.MTU, b.MTU)
		}
		for rank := range plans {
			port := peer.PeerPort
			if rank == 1 {
				for _, row := range peers1 {
					if row.Interface == b.Name {
						port = row.PeerPort
					}
				}
			}
			plans[rank] = append(plans[rank], opticalPlan{Interface: names[rank], PeerInterface: names[1-rank], LocalCIDR: pair[rank].String(), PeerIP: pair[1-rank].Addr().String(), PeerPort: port, MTU: mtu, DirectRoute: pair[rank].Masked() != pair[1-rank].Masked()})
		}
	}
	if len(plans[0]) == 0 {
		return plans, fmt.Errorf("%w: 两台算力舱没有互通的光口，请检查光纤和光模块", errOpticalDiscoveryPending)
	}
	return plans, nil
}

func resolveSharedFourRailSubnets(snapshots [2]opticalSnapshot, devices []Device, plans [2][]opticalPlan) [2][]opticalPlan {
	if len(plans[0]) != 4 || len(plans[1]) != 4 || len(devices) != 2 {
		return plans
	}
	needsRepair := false
	used := []netip.Prefix{}
	for i := 0; i < 4; i++ {
		if plans[0][i].DirectRoute || plans[1][i].DirectRoute {
			needsRepair = true
			continue
		}
		if p, err := netip.ParsePrefix(plans[0][i].LocalCIDR); err == nil {
			used = append(used, p.Masked())
		}
	}
	if !needsRepair {
		return plans
	}
	links := [2]map[string]opticalInterface{opticalLinks(snapshots[0], devices[0].IP), opticalLinks(snapshots[1], devices[1].IP)}
	for i := 0; i < 4; i++ {
		if !plans[0][i].DirectRoute && !plans[1][i].DirectRoute {
			continue
		}
		names := [2]string{plans[0][i].Interface, plans[1][i].Interface}
		a, okA := links[0][names[0]]
		b, okB := links[1][names[1]]
		if !okA || !okB {
			continue
		}
		available := func(prefix netip.Prefix) bool {
			if !opticalSubnetFree(prefix, snapshots, names) {
				return false
			}
			for _, other := range used {
				if prefixesOverlap(prefix, other) {
					return false
				}
			}
			return true
		}
		var pair [2]netip.Prefix
		for _, left := range a.Addresses {
			pa, err := netip.ParsePrefix(left)
			if err != nil || !usableOpticalAddress(pa) || !available(pa.Masked()) {
				continue
			}
			for _, right := range b.Addresses {
				pb, err := netip.ParsePrefix(right)
				if err == nil && usableOpticalAddress(pb) && pa.Masked() == pb.Masked() && pa.Addr() != pb.Addr() {
					pair = [2]netip.Prefix{pa, pb}
					break
				}
			}
			if pair[0].IsValid() {
				break
			}
		}
		if pair[0].IsValid() {
			used = append(used, pair[0].Masked())
			plans[0][i].LocalCIDR = pair[0].String()
			plans[0][i].PeerIP = pair[1].Addr().String()
			plans[0][i].DirectRoute = false
			plans[1][i].LocalCIDR = pair[1].String()
			plans[1][i].PeerIP = pair[0].Addr().String()
			plans[1][i].DirectRoute = false
		}
	}
	return plans
}

// Read both ends until four native pairings and their current MACs are stable.
func waitOpticalDiscovery(ctx context.Context, devices []Device,
	action func(int, map[string]any) (opticalSnapshot, error), timing opticalDiscoveryTiming) ([2]opticalSnapshot, [2][]opticalPlan, error) {
	var snapshots [2]opticalSnapshot
	var plans [2][]opticalPlan
	started := time.Now()
	var stableSince time.Time
	var lastKey string
	for {
		for rank := range snapshots {
			if err := ctx.Err(); err != nil {
				return snapshots, plans, err
			}
			var err error
			req := map[string]any{"action": "snapshot"}
			var peerMACs []string
			for other := range snapshots {
				if other == rank {
					continue
				}
				for _, link := range snapshots[other].Interfaces {
					if opticalName(link.Name) && link.MAC != "" {
						peerMACs = append(peerMACs, link.MAC)
					}
				}
			}
			if len(peerMACs) > 0 {
				req["peerMacs"] = peerMACs
			}
			snapshots[rank], err = action(rank, req)
			if err != nil {
				return snapshots, plans, err
			}
			for _, name := range []string{"mgbe0_0", "mgbe1_0", "mgbe2_0", "mgbe3_0"} {
				if detail := snapshots[rank].DiscoveryErrors[name]; detail != "" {
					return snapshots, plans, fmt.Errorf("第 %d 台光口 %s 发现失败: %s", rank+1, name, detail)
				}
			}
		}
		var err error
		plans, err = planOpticalNetwork(snapshots, devices)
		if err == nil {
			plans = resolveSharedFourRailSubnets(snapshots, devices, plans)
			err = validateFourOpticalPlans(plans)
			if err != nil && (len(plans[0]) != 4 || len(plans[1]) != 4) {
				err = fmt.Errorf("%w: %v", errOpticalDiscoveryPending, err)
			}
		}
		now := time.Now()
		if err != nil {
			if !errors.Is(err, errOpticalDiscoveryPending) {
				return snapshots, plans, err
			}
			stableSince = time.Time{}
			lastKey = ""
		} else {
			var macs [2][]string
			for rank := range plans {
				links := opticalLinks(snapshots[rank], devices[rank].IP)
				for _, row := range plans[rank] {
					macs[rank] = append(macs[rank], links[row.Interface].MAC)
				}
			}
			encoded, _ := json.Marshal(struct {
				Plans [2][]opticalPlan
				MACs  [2][]string
			}{plans, macs})
			key := string(encoded)
			if stableSince.IsZero() || key != lastKey {
				stableSince, lastKey = now, key
			}
			if now.Sub(started) >= timing.minimum && now.Sub(stableSince) >= timing.stable {
				return snapshots, plans, nil
			}
		}
		if now.Sub(started) >= timing.timeout {
			if err != nil {
				return snapshots, plans, err
			}
			return snapshots, plans, errors.New("光口配对或 MAC 持续变化，未在期限内稳定")
		}
		select {
		case <-ctx.Done():
			return snapshots, plans, ctx.Err()
		case <-time.After(timing.poll):
		}
	}
}

func opticalMTURepairNeeded(plans [2][]opticalPlan) bool {
	for _, row := range plans[0] {
		if row.MTU < 1500 {
			return true
		}
	}
	return false
}

// Repair both ends of a low-MTU pairing before generating the final address
// plan. Drivers may adjust a requested MTU, so plan only from read-back values.
func repairOpticalMTUs(ctx context.Context, snapshots [2]opticalSnapshot, plans [2][]opticalPlan,
	action func(int, map[string]any) (opticalSnapshot, error), progress func(string)) ([2]opticalSnapshot, error) {
	var repairs [2][]opticalPlan
	for rank := range plans {
		for _, row := range plans[rank] {
			if row.MTU < 1500 {
				repairs[rank] = append(repairs[rank], row)
			}
		}
	}
	if len(repairs[0]) == 0 {
		return snapshots, nil
	}
	if progress != nil {
		progress(fmt.Sprintf("自动修复双机光口 MTU：实际生效值调整为 %d", opticalTargetMTU))
	}
	for rank := range repairs {
		var err error
		snapshots[rank], err = action(rank, map[string]any{"action": "repair_mtu", "links": repairs[rank], "mtu": opticalTargetMTU})
		if err != nil {
			return snapshots, fmt.Errorf("第 %d 台光口 MTU 自动修复失败: %w", rank+1, err)
		}
	}
	// A driver requiring a link down/up may take a moment to regain carrier.
	deadline := time.Now().Add(10 * time.Second)
	for {
		ready := true
		for rank := range repairs {
			var err error
			snapshots[rank], err = action(rank, map[string]any{"action": "snapshot"})
			if err != nil {
				return snapshots, err
			}
			for _, row := range repairs[rank] {
				found := false
				for _, link := range snapshots[rank].Interfaces {
					if link.Name == row.Interface {
						found = link.Up && link.Carrier && link.MTU == opticalTargetMTU
						if link.MTU != opticalTargetMTU {
							return snapshots, fmt.Errorf("第 %d 台光口 %s MTU 修复未生效：实际 %d，目标 %d", rank+1, link.Name, link.MTU, opticalTargetMTU)
						}
					}
				}
				ready = ready && found
			}
		}
		if ready {
			return snapshots, nil
		}
		if time.Now().After(deadline) {
			return snapshots, errors.New("光口 MTU 已调整，但链路未在期限内恢复")
		}
		select {
		case <-ctx.Done():
			return snapshots, ctx.Err()
		case <-time.After(300 * time.Millisecond):
		}
	}
}

func discoverOpticalNetwork(ctx context.Context, devices []Device,
	action func(int, map[string]any) (opticalSnapshot, error), timing opticalDiscoveryTiming,
	progress func(string)) ([2]opticalSnapshot, [2][]opticalPlan, error) {
	snapshots, plans, err := waitOpticalDiscovery(ctx, devices, action, timing)
	for err == nil && opticalMTURepairNeeded(plans) {
		snapshots, err = repairOpticalMTUs(ctx, snapshots, plans, action, progress)
		if err != nil {
			break
		}
		// Carrier recovery alone is insufficient: a down/up can also reactivate
		// an NM profile and replace its MAC. Require new signed packets from
		// both ends, rather than using the pre-repair pairing cache.
		for rank := range snapshots {
			if _, err = action(rank, map[string]any{"action": "reset_discovery"}); err != nil {
				return snapshots, plans, err
			}
		}
		timing.minimum = timing.stable
		snapshots, plans, err = waitOpticalDiscovery(ctx, devices, action, timing)
	}
	return snapshots, plans, err
}

func networkActionPath(secret string, action any) string {
	body, _ := json.Marshal(action)
	encoded := base64.RawURLEncoding.EncodeToString(body)
	stamp := strconv.FormatInt(time.Now().Unix(), 10)
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write([]byte(stamp + ":" + encoded))
	return "/action/" + encoded + "?time=" + stamp + "&sig=" + hex.EncodeToString(mac.Sum(nil))
}

func networkCompose(device, peer Device, job, pair, secret string, port int, tuning ...bool) string {
	settings, _ := json.Marshal(map[string]any{"serial": device.SerialNumber, "peerSerial": peer.SerialNumber,
		"managementIP": device.IP, "job": job, "pair": pair, "secret": secret, "port": port, "lifetime": 220,
		"sharedLockDir": "/shared-optical-lock", "irqAffinity": true,
		"runtimeTuning": len(tuning) > 0 && tuning[0], "fecDir": "/host-fec", "napiDir": "/host-napi", "udevDir": "/udev",
		"dispatcherDir":             "/nm-dispatcher",
		"nmConfDir":                 "/nm-conf",
		"nmConnectionsDir":          "/nm-connections",
		"legacyTuningDropInDir":     "/legacy-tuning-drop-in",
		"driverSignatureRequired":   true,
		"hardwareSignatureRequired": true,
		"hardwareModelFile":         "/host-hardware-model",
		"tcpSocketMaxBytes":         16 << 20,
		"socketLimitsDir":           "/host-tcp-limits",
		"sysctlDir":                 "/sysctl",
		"compatLockDirs":            []string{"/legacy-glm-lock", "/legacy-deepseek-lock", "/legacy-vision-lock"},
		"irqRoot":                   "/host-irq", "interruptsPath": "/host-interrupts"})
	entrypoint, _ := json.Marshal([]string{"python3", "-c", "import base64;exec(compile(base64.b64decode('" + base64.StdEncoding.EncodeToString(networkHelper) + "'),'qwen4-35b-a3b-bf16-network','exec'))"})
	return fmt.Sprintf(`services:
  network:
    image: %s
    pull_policy: never
    entrypoint: %s
    network_mode: host
    runtime: runc
    restart: "no"
    cap_drop: [ALL]
    cap_add: [NET_ADMIN, NET_RAW, DAC_OVERRIDE]
    environment:
      NVIDIA_VISIBLE_DEVICES: "void"
      QWEN4_BF16_NETWORK_CONFIG: %s
    volumes:
      - /var/lib/lzc-ai-agent/qwen4-35b-a3b-bf16-network:/state
      - /var/lib/lzc-ai-agent/optical-network-shared:/shared-optical-lock
      - /var/lib/lzc-ai-agent/glm53f-network:/legacy-glm-lock
      - /var/lib/lzc-ai-agent/deepseek41-network:/legacy-deepseek-lock
      - /var/lib/lzc-ai-agent/deepseek-v4-network:/legacy-vision-lock
      - /etc/netplan:/netplan
      - /etc/sysctl.d:/sysctl
      - /proc/sys/net/core/rmem_max:/host-tcp-limits/rmem_max
      - /proc/sys/net/core/wmem_max:/host-tcp-limits/wmem_max
      - /proc/irq:/host-irq
      - /proc/interrupts:/host-interrupts:ro
      - /proc/device-tree/model:/host-hardware-model:ro
      - /etc/udev/rules.d:/udev
      - /etc/NetworkManager/dispatcher.d:/nm-dispatcher
      - /etc/NetworkManager/conf.d:/nm-conf
      - /etc/NetworkManager/system-connections:/nm-connections
      - /etc/systemd/system/lzc-mgbe-throughput-parity.service.d:/legacy-tuning-drop-in
      - /sys/class/net/mgbe0_0/device/nvethernet/pcs_baser_fec:/host-fec/mgbe0_0
      - /sys/class/net/mgbe1_0/device/nvethernet/pcs_baser_fec:/host-fec/mgbe1_0
      - /sys/class/net/mgbe2_0/device/nvethernet/pcs_baser_fec:/host-fec/mgbe2_0
      - /sys/class/net/mgbe3_0/device/nvethernet/pcs_baser_fec:/host-fec/mgbe3_0
      - /sys/class/net/mgbe0_0/threaded:/host-napi/mgbe0_0
      - /sys/class/net/mgbe1_0/threaded:/host-napi/mgbe1_0
      - /sys/class/net/mgbe2_0/threaded:/host-napi/mgbe2_0
      - /sys/class/net/mgbe3_0/threaded:/host-napi/mgbe3_0
    healthcheck:
      test: [CMD, python3, -c, %s]
      interval: 1s
      timeout: 3s
      retries: 10
      start_period: 2s
`, defaultRuntimeImage(), entrypoint, strconv.Quote(string(settings)), strconv.Quote(fmt.Sprintf("import urllib.request;urllib.request.urlopen('http://127.0.0.1:%d/health',timeout=2).read()", port)))
}

func (s *Server) opticalAction(ctx context.Context, device Device, userID string, port int, secret string, action any) (opticalSnapshot, error) {
	var result HealthResponse
	err := s.postHostJSON(ctx, "/devices/"+url.PathEscape(device.SerialNumber)+"/services/health", HealthRequest{Port: port, Path: networkActionPath(secret, action)}, userID, &result)
	var snapshot opticalSnapshot
	if err != nil {
		return snapshot, err
	}
	if !result.Healthy {
		return snapshot, fmt.Errorf("光口检查组件不可用: %s", result.Error)
	}
	if err := json.Unmarshal([]byte(result.Body), &snapshot); err != nil {
		return snapshot, err
	}
	if !snapshot.OK {
		return snapshot, errors.New(snapshot.Error)
	}
	if snapshot.Serial != device.SerialNumber {
		return snapshot, errors.New("光口检查组件的设备身份不匹配")
	}
	return snapshot, nil
}

// Rollback and each device stop have independent budgets. Host process/stop
// may wait for Agent/Compose shutdown; a shared 20s deadline can expire before
// the second device even receives its stop request.
func (s *Server) cleanupOpticalNetwork(devices []Device, started []int, completed bool, userID string, port int, secret, serviceID string) error {
	var result error
	for _, rank := range started {
		if !completed {
			rollback, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			_, rollbackErr := s.opticalAction(rollback, devices[rank], userID, port, secret, map[string]any{"action": "rollback"})
			cancel()
			if rollbackErr != nil {
				result = errors.Join(result, fmt.Errorf("第 %d 台光口回滚未确认（组件退出时会重试）: %w", rank+1, rollbackErr))
			}
		}
		// Stop, not delete: Agent deletion also removes the shared inference image.
		cleanup, cancel := context.WithTimeout(context.Background(), processStopTimeout)
		stopErr := s.postHostJSONWithClient(cleanup, s.stopClient, "/devices/"+url.PathEscape(devices[rank].SerialNumber)+"/process/stop", ProcessStopRequest{PackageIDs: []string{serviceID}}, userID, nil)
		cancel()
		if stopErr != nil {
			result = errors.Join(result, fmt.Errorf("关闭第 %d 台光口检查组件失败: %w", rank+1, stopErr))
		}
	}
	return result
}

func defaultRuntimeImage() string {
	return "local/qwen4-35b-a3b-bf16-thor:0.1.3"
}

func (s *Server) prepareOpticalNetwork(ctx context.Context, devices []Device, userID string, progress func(string), tuning ...bool) (network opticalNetwork, err error) {
	ctx, cancel := context.WithTimeout(ctx, networkTimeout)
	defer cancel()
	if len(devices) != 2 {
		return network, errors.New("光口修复需要两台设备")
	}
	var prepared struct {
		SerialNumbers      [2]string        `json:"serialNumbers"`
		TxID               string           `json:"txId"`
		Plans              [2][]opticalPlan `json:"plans"`
		Transport          string           `json:"transport"`
		DriverSignatures   [2]string        `json:"driverSignatures,omitempty"`
		HardwareSignatures [2]string        `json:"hardwareSignatures,omitempty"`
	}
	request := map[string]any{"serialNumbers": []string{devices[0].SerialNumber, devices[1].SerialNumber}, "requirements": modelOpticalRequirements}
	if err = s.postHostJSONWithClient(ctx, s.deploymentClient, "/optical/prepare", request, userID, &prepared); err != nil {
		return network, fmt.Errorf("AI Pod 双机光口准备失败: %w", err)
	}
	plans := prepared.Plans
	if prepared.SerialNumbers != [2]string{devices[0].SerialNumber, devices[1].SerialNumber} || (prepared.Transport != "tcp" && prepared.Transport != "tmr") || prepared.TxID == "" || len(plans[0]) < modelOpticalRequirements.MinRails || len(plans[0]) != len(plans[1]) || len(plans[0]) > 4 {
		return network, errors.New("AI Pod 返回的光口数量或事务 ID 无效")
	}
	for rank, rows := range plans {
		for i, row := range rows {
			peer := plans[1-rank][i]
			prefix, parseErr := netip.ParsePrefix(peer.LocalCIDR)
			if parseErr != nil || row.PeerIP != prefix.Addr().String() || row.PeerInterface != peer.Interface || !row.TCPVerified || row.MTU < modelOpticalRequirements.MinMTU {
				return network, errors.New("AI Pod 返回的双端链路验收信息不完整")
			}
		}
	}
	if err = validateFourOpticalPlans(plans); err != nil {
		return network, err
	}
	for rank := 0; rank < 2; rank++ {
		if validSHA256Hex(prepared.DriverSignatures[rank]) {
			network.DriverSignatures[rank] = prepared.DriverSignatures[rank]
		} else {
			network.DriverSignatures[rank] = fmt.Sprintf("%x", sha256.Sum256([]byte("aipod-optical-driver-v1\n"+prepared.Transport+"\n"+devices[rank].Model+"\n"+devices[rank].TwModel+"\n"+config.RuntimeVersion)))
		}
		if validSHA256Hex(prepared.HardwareSignatures[rank]) {
			network.HardwareSignatures[rank] = prepared.HardwareSignatures[rank]
		} else {
			network.HardwareSignatures[rank] = fmt.Sprintf("%x", sha256.Sum256([]byte("aipod-optical-hardware-v1\n"+devices[rank].Model+"\n"+devices[rank].TwModel+"\n"+devices[rank].SerialNumber)))
		}
	}
	selected := 0
	preferred := strings.TrimSpace(os.Getenv("QWEN4_BF16_NETWORK_INTERFACE"))
	for index, row := range plans[0] {
		if row.Interface == preferred {
			selected = index
		}
	}
	network.Interfaces = [2]string{plans[0][selected].Interface, plans[1][selected].Interface}
	for rank := range plans {
		for _, row := range plans[rank] {
			network.LocalIPs[rank] = append(network.LocalIPs[rank], strings.Split(row.LocalCIDR, "/")[0])
			network.PeerIPs[rank] = append(network.PeerIPs[rank], row.PeerIP)
		}
	}
	network.Master = strings.Split(plans[0][selected].LocalCIDR, "/")[0]
	network.Rails = len(plans[0])
	network.PromptRails = "4"
	network.ManagementIP = devices[0].IP
	straightPaired := network.Rails == 4
	for _, row := range plans[0] {
		if row.Interface != row.PeerInterface {
			straightPaired = false
			break
		}
	}
	network.TMRReady = prepared.Transport == "tmr" && straightPaired
	if progress != nil {
		progress(fmt.Sprintf("双机光口已就绪：%d 对链路，主设备 %s → 非主设备 %s", network.Rails, network.Interfaces[0], network.Interfaces[1]))
	}
	return network, nil
}

// Native four-rail TCP matches primary IPv4 subnets. A /32 peer route alone
// cannot enable four rails, so fail before mutating either node.
func validateFourOpticalPlans(plans [2][]opticalPlan) error {
	if len(plans[0]) != 4 || len(plans[1]) != 4 {
		return errors.New("需要四对互通的光口，不能降级为单路通信")
	}
	seen := map[netip.Prefix]bool{}
	for i, row := range plans[0] {
		local, err := netip.ParsePrefix(row.LocalCIDR)
		peer, peerErr := netip.ParsePrefix(plans[1][i].LocalCIDR)
		if err != nil || peerErr != nil || row.DirectRoute || plans[1][i].DirectRoute || local.Masked() != peer.Masked() || seen[local.Masked()] {
			return errors.New("四光口需要四个独立且两端一致的主 IPv4 子网；保留现有地址并停止部署")
		}
		seen[local.Masked()] = true
	}
	return nil
}
