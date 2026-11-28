package server

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/swaputil"
)

func TestInflightSSEParser_OpenAIAndLlamaTimingsAcrossChunks(t *testing.T) {
	var p inflightSSEParser

	// Split a single SSE event across two Feed calls.
	chunk1 := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"Hello ")
	p1 := p.Feed(chunk1)
	if p1.SawToken || p1.EstOutput != 0 {
		t.Fatalf("unexpected progress on partial line: %+v", p1)
	}

	chunk2 := []byte("world!\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"reasoning_content\":\"12345678\"}}]}\n")
	p2 := p.Feed(chunk2)
	if !p2.SawToken {
		t.Fatal("expected SawToken=true")
	}
	// "Hello world!" (12) + "12345678" (8) = 20 chars -> 5 tokens
	if p2.EstOutput != 5 {
		t.Fatalf("EstOutput = %d, want 5", p2.EstOutput)
	}

	chunk3 := []byte("data: {\"usage\":{\"prompt_tokens\":42,\"completion_tokens\":9},\"timings\":{\"prompt_n\":40,\"cache_n\":2,\"predicted_n\":9}}\n")
	p3 := p.Feed(chunk3)
	if !p3.HasExactInput || p3.ExactInput != 42 {
		t.Errorf("ExactInput = (%v, %d), want (true, 42)", p3.HasExactInput, p3.ExactInput)
	}
	if !p3.HasExactOutput || p3.ExactOutput != 9 {
		t.Errorf("ExactOutput = (%v, %d), want (true, 9)", p3.HasExactOutput, p3.ExactOutput)
	}
}

func TestInflightSSEParser_AnthropicStream(t *testing.T) {
	var p inflightSSEParser

	p1 := p.Feed([]byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":200,\"cache_creation_input_tokens\":5}}}\n\n"))
	if !p1.HasExactInput || p1.ExactInput != 215 {
		t.Fatalf("message_start input = (%v, %d), want (true, 215)", p1.HasExactInput, p1.ExactInput)
	}

	p2 := p.Feed([]byte("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"abcdefgh\"}}\n\n"))
	if !p2.SawToken || p2.EstOutput != 2 {
		t.Fatalf("content_block_delta = %+v, want SawToken=true EstOutput=2", p2)
	}

	p3 := p.Feed([]byte("event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":77}}\n\n"))
	if !p3.HasExactOutput || p3.ExactOutput != 77 {
		t.Fatalf("message_delta output = (%v, %d), want (true, 77)", p3.HasExactOutput, p3.ExactOutput)
	}
}

func TestInflightSSEParser_DiscardsOversizedLineAndRecovers(t *testing.T) {
	var p inflightSSEParser

	huge := "data: " + strings.Repeat("x", inflightSSEMaxLineBytes+100) + "\n"
	p1 := p.Feed([]byte(huge))
	if p1.SawToken || p1.EstOutput != 0 {
		t.Fatalf("unexpected progress on oversized line: %+v", p1)
	}

	p2 := p.Feed([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"abcd\"}}]}\n"))
	if !p2.SawToken || p2.EstOutput != 1 {
		t.Fatalf("failed to recover after oversized line: %+v", p2)
	}
}

func TestInflightMiddleware_PopulatesPayloadAndTokenMetrics(t *testing.T) {
	tracker := newInflightTracker()
	cfg := config.Config{}
	body := []byte(`{"model":"m1","messages":[{"role":"user","content":"Hello there friend!"}]}`)

	var during swaputil.InFlightRequestsEvent
	handler := CreateInflightMiddleware(tracker, cfg)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"12345678\"}}]}\n\n"))
		time.Sleep(15 * time.Millisecond)
		_, _ = w.Write([]byte("data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3}}\n\ndata: [DONE]\n\n"))
		during = tracker.Current()
	}))

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	if _, err := swaputil.FetchContext(req, config.Config{Models: map[string]config.ModelConfig{"m1": {}}}); err != nil {
		t.Fatalf("FetchContext() error = %v", err)
	}

	handler.ServeHTTP(httptest.NewRecorder(), req)

	if len(during.Requests) != 1 {
		t.Fatalf("inflight count = %d, want 1", len(during.Requests))
	}
	entry := during.Requests[0]
	if entry.ReqBytes != int64(len(body)) {
		t.Errorf("ReqBytes = %d, want %d", entry.ReqBytes, len(body))
	}
	if entry.InputTokens != 12 || entry.InputTokensEst {
		t.Errorf("InputTokens = (%d, est=%v), want (12, est=false)", entry.InputTokens, entry.InputTokensEst)
	}
	if entry.OutputTokens != 3 || entry.OutputTokensEst {
		t.Errorf("OutputTokens = (%d, est=%v), want (3, est=false)", entry.OutputTokens, entry.OutputTokensEst)
	}
	if entry.FirstTokenMs <= 0 {
		t.Errorf("FirstTokenMs = %d, want > 0", entry.FirstTokenMs)
	}
}
