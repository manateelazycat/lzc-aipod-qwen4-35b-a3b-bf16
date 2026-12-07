package lpk

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"

	"qwen4-bf16-deployer/internal/config"
)

func TestParameterContractEnforcement(t *testing.T) {
	srv := newTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, []any{})
	}))

	for _, query := range []string{
		"/api/v1/deployments/requirements?serialNumber=sn-1",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=3145728&modelProvider=modelscope",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=131072&modelProvider=modelscope",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=32768&modelProvider=huggingface&concurrency=2",
	} {
		req := httptest.NewRequest(http.MethodGet, query, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 for %s, got %d (%s)", query, rec.Code, rec.Body.String())
		}
	}

	for _, query := range []string{
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=8192",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=131073",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=262144&maxModelLen=131072",
		"/api/v1/deployments/requirements?serialNumber=sn-1&modelProvider=cdn",
		"/api/v1/deployments/requirements?serialNumber=sn-1&concurrency=0",
		"/api/v1/deployments/requirements?serialNumber=sn-1&concurrency=17",
		"/api/v1/deployments/requirements?serialNumber=sn-1&unknownParam=1",
	} {
		req := httptest.NewRequest(http.MethodGet, query, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for %s, got %d (%s)", query, rec.Code, rec.Body.String())
		}
	}

	badPayloads := []string{
		`{"serialNumbers":["sn-1","sn-2"],"contextLength":131072,"parameters":{"contextLength":65536}}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"unknownKey":"abc"}}`,
		`{"serialNumbers":["sn-1","sn-2"],"concurrency":17}`,
		`{"serialNumbers":["sn-1"],"concurrency":4}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"contextLength":131072.5}}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"contextLength":4194304}}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"modelProvider":"registry"}}`,
		`{"serialNumbers":["sn-1","sn-2"],"mode":"turbo"}`,
	}
	for _, body := range badPayloads {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/deployments", bytes.NewBufferString(body))
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for payload %s, got %d (%s)", body, rec.Code, rec.Body.String())
		}
	}

	okCtx := config.MaxContextLength
	okConc := 8
	s, err := NormalizeDeployRequest(deployRequest{
		Mode:          string(config.ModeFixed),
		ContextLength: &okCtx,
		Concurrency:   &okConc,
		ModelProvider: "huggingface",
		Parameters: map[string]any{
			"contextLength": okCtx,
			"concurrency":   okConc,
			"modelProvider": "huggingface",
		},
	})
	if err != nil || s.ContextLength != config.MaxContextLength || s.ModelProvider != "huggingface" || s.Concurrency != okConc {
		t.Fatalf("unexpected normalized settings: %+v, err=%v", s, err)
	}
}
