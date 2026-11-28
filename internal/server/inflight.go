package server

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/mostlygeek/llama-swap/internal/chain"
	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/event"
	"github.com/mostlygeek/llama-swap/internal/swaputil"
	"github.com/tidwall/gjson"
)

const inflightUpdateInterval = 250 * time.Millisecond
const inflightOutboxSize = 128

const (
	inflightOperationSnapshot = "snapshot"
	inflightOperationUpsert   = "upsert"
	inflightOperationRemove   = "remove"
)

type inflightStartContextKey struct{}

func markInflightStart(r *http.Request) *http.Request {
	if _, ok := r.Context().Value(inflightStartContextKey{}).(time.Time); ok {
		return r
	}
	return r.WithContext(context.WithValue(r.Context(), inflightStartContextKey{}, time.Now()))
}

func inflightStart(r *http.Request) time.Time {
	if started, ok := r.Context().Value(inflightStartContextKey{}).(time.Time); ok {
		return started
	}
	return time.Now()
}

// inflightTracker tracks in-flight model-dispatched requests and their
// cancellable contexts.
type inflightTracker struct {
	nextID atomic.Uint64

	// mu serializes state mutations and their corresponding outbox writes so
	// request updates keep the same order in which they were applied.
	mu       sync.RWMutex
	requests map[string]*inflightRequest

	updates          chan swaputil.InFlightRequestsEvent
	needsSnapshot    atomic.Bool
	publisherRunning atomic.Bool
	publish          func(swaputil.InFlightRequestsEvent)
}

type inflightRequest struct {
	entry       swaputil.InflightRequestEntry
	cancel      context.CancelFunc
	lastEmitted time.Time
	timer       *time.Timer
}

func newInflightTracker() *inflightTracker {
	return newInflightTrackerWithPublisher(inflightOutboxSize, func(update swaputil.InFlightRequestsEvent) {
		event.Emit(update)
	})
}

func newInflightTrackerWithPublisher(size int, publish func(swaputil.InFlightRequestsEvent)) *inflightTracker {
	t := &inflightTracker{
		requests: make(map[string]*inflightRequest),
		updates:  make(chan swaputil.InFlightRequestsEvent, size),
		publish:  publish,
	}
	return t
}

func (t *inflightTracker) Add(r *http.Request, cancel context.CancelFunc) string {
	id := strconv.FormatUint(t.nextID.Add(1), 10)
	entry := swaputil.InflightRequestEntry{
		ID:          id,
		Timestamp:   inflightStart(r),
		ReqPath:     r.URL.Path,
		Method:      r.Method,
		ReqHeaders:  headerMap(r.Header),
		RemoteIP:    clientIP(r),
		RespHeaders: map[string]string{},
	}
	redactHeaders(entry.ReqHeaders)
	if data, ok := swaputil.ReadContext(r.Context()); ok {
		entry.Model = data.ModelID
		entry.ReqBytes = data.ReqBytes
		if data.EstInputTokens > 0 {
			entry.InputTokens = data.EstInputTokens
			entry.InputTokensEst = true
		}
		entry.Metadata = copyMetadata(data.Metadata)
	}
	if entry.ReqBytes == 0 && r.ContentLength > 0 {
		entry.ReqBytes = r.ContentLength
	}

	t.mu.Lock()
	req := &inflightRequest{entry: entry, cancel: cancel, lastEmitted: time.Now()}
	t.requests[id] = req
	t.enqueueLocked(upsertInflightEvent(req.entry))
	t.mu.Unlock()
	return id
}

func (t *inflightTracker) Remove(id string) {
	t.mu.Lock()
	req, ok := t.requests[id]
	if ok {
		delete(t.requests, id)
		if req.timer != nil {
			req.timer.Stop()
		}
		t.enqueueLocked(swaputil.InFlightRequestsEvent{Operation: inflightOperationRemove, ID: id})
	}
	t.mu.Unlock()
}

func (t *inflightTracker) SetResponseHeaders(id string, headers http.Header) {
	values := headerMap(headers)
	redactHeaders(values)

	t.mu.Lock()
	req, ok := t.requests[id]
	if ok {
		req.entry.RespHeaders = values
		req.lastEmitted = time.Now()
		t.enqueueLocked(upsertInflightEvent(req.entry))
	}
	t.mu.Unlock()
}

type inflightProgress struct {
	HasExactInput  bool
	ExactInput     int
	HasExactOutput bool
	ExactOutput    int
	EstOutput      int
	SawToken       bool
}

func (p inflightProgress) hasChanges() bool {
	return p.HasExactInput || p.HasExactOutput || p.EstOutput > 0 || p.SawToken
}

func (t *inflightTracker) AddResponseBytes(id string, total int) {
	t.AddResponseProgress(id, total, inflightProgress{})
}

func (t *inflightTracker) AddResponseProgress(id string, total int, progress inflightProgress) {
	if total <= 0 && !progress.hasChanges() {
		return
	}

	t.mu.Lock()
	req, ok := t.requests[id]
	if !ok {
		t.mu.Unlock()
		return
	}
	if total > 0 {
		req.entry.RespBytes += int64(total)
	}
	if progress.HasExactInput {
		req.entry.InputTokens = progress.ExactInput
		req.entry.InputTokensEst = false
	}
	if progress.HasExactOutput {
		req.entry.OutputTokens = progress.ExactOutput
		req.entry.OutputTokensEst = false
	} else if progress.EstOutput > req.entry.OutputTokens && (req.entry.OutputTokens == 0 || req.entry.OutputTokensEst) {
		req.entry.OutputTokens = progress.EstOutput
		req.entry.OutputTokensEst = true
	}
	if progress.SawToken && req.entry.FirstTokenMs == 0 {
		firstMs := time.Since(req.entry.Timestamp).Milliseconds()
		if firstMs <= 0 {
			firstMs = 1
		}
		req.entry.FirstTokenMs = firstMs
	}

	now := time.Now()
	remaining := inflightUpdateInterval - now.Sub(req.lastEmitted)
	if remaining <= 0 && req.timer == nil {
		req.lastEmitted = now
		t.enqueueLocked(upsertInflightEvent(req.entry))
		t.mu.Unlock()
		return
	}
	if req.timer == nil {
		if remaining < 0 {
			remaining = 0
		}
		req.timer = time.AfterFunc(remaining, func() { t.emitPending(id) })
	}
	t.mu.Unlock()
}

func (t *inflightTracker) emitPending(id string) {
	t.mu.Lock()
	req, ok := t.requests[id]
	if !ok {
		t.mu.Unlock()
		return
	}
	req.timer = nil
	req.lastEmitted = time.Now()
	t.enqueueLocked(upsertInflightEvent(req.entry))
	t.mu.Unlock()
}

// enqueueLocked adds an update without allowing event-bus backpressure to
// block the request path. On overflow, a later snapshot replaces any dropped
// incremental updates with the tracker's authoritative state.
func (t *inflightTracker) enqueueLocked(update swaputil.InFlightRequestsEvent) {
	select {
	case t.updates <- update:
	default:
		t.needsSnapshot.Store(true)
	}
	t.startPublisher()
}

func (t *inflightTracker) startPublisher() {
	if t.publisherRunning.CompareAndSwap(false, true) {
		go t.publishUpdates()
	}
}

func (t *inflightTracker) publishUpdates() {
	for {
		select {
		case update := <-t.updates:
			t.publish(refreshInflightElapsed(update))
			t.publishRecoverySnapshots()
		default:
			t.publisherRunning.Store(false)
			// An enqueue racing with the transition to idle either starts a new
			// publisher or leaves work here for this publisher to reclaim.
			if len(t.updates) > 0 && t.publisherRunning.CompareAndSwap(false, true) {
				continue
			}
			return
		}
	}
}

func (t *inflightTracker) publishRecoverySnapshots() {
	for t.needsSnapshot.Swap(false) {
		t.discardQueuedUpdates()
		t.publish(t.Current())
	}
}

func (t *inflightTracker) discardQueuedUpdates() {
	for {
		select {
		case <-t.updates:
		default:
			return
		}
	}
}

func (t *inflightTracker) Cancel(id string) bool {
	t.mu.RLock()
	req, ok := t.requests[id]
	t.mu.RUnlock()
	if !ok {
		return false
	}
	req.cancel()
	return true
}

func (t *inflightTracker) Current() swaputil.InFlightRequestsEvent {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return swaputil.InFlightRequestsEvent{
		Operation: inflightOperationSnapshot,
		Requests:  t.snapshotLocked(),
	}
}

func (t *inflightTracker) snapshotLocked() []swaputil.InflightRequestEntry {
	requests := make([]swaputil.InflightRequestEntry, 0, len(t.requests))
	for _, req := range t.requests {
		requests = append(requests, copyInflightEntry(req.entry))
	}
	sort.Slice(requests, func(i, j int) bool {
		if requests[i].Timestamp.Equal(requests[j].Timestamp) {
			return requests[i].ID < requests[j].ID
		}
		return requests[i].Timestamp.Before(requests[j].Timestamp)
	})
	return requests
}

func upsertInflightEvent(entry swaputil.InflightRequestEntry) swaputil.InFlightRequestsEvent {
	entry = copyInflightEntry(entry)
	return swaputil.InFlightRequestsEvent{Operation: inflightOperationUpsert, Request: &entry}
}

func copyInflightEntry(entry swaputil.InflightRequestEntry) swaputil.InflightRequestEntry {
	entry.Metadata = copyMetadata(entry.Metadata)
	entry.ReqHeaders = copyStringMap(entry.ReqHeaders)
	entry.RespHeaders = copyStringMap(entry.RespHeaders)
	setInflightElapsed(&entry)
	return entry
}

func refreshInflightElapsed(update swaputil.InFlightRequestsEvent) swaputil.InFlightRequestsEvent {
	if update.Request != nil {
		entry := *update.Request
		setInflightElapsed(&entry)
		update.Request = &entry
	}
	for i := range update.Requests {
		setInflightElapsed(&update.Requests[i])
	}
	return update
}

func setInflightElapsed(entry *swaputil.InflightRequestEntry) {
	elapsed := time.Since(entry.Timestamp)
	if elapsed < 0 {
		elapsed = 0
	}
	entry.ElapsedMs = elapsed.Milliseconds()
}

func copyStringMap(values map[string]string) map[string]string {
	if values == nil {
		return nil
	}
	out := make(map[string]string, len(values))
	for key, value := range values {
		out[key] = value
	}
	return out
}

func copyMetadata(metadata map[string]string) map[string]string {
	if len(metadata) == 0 {
		return nil
	}
	out := make(map[string]string, len(metadata))
	for k, v := range metadata {
		out[k] = v
	}
	return out
}

const inflightSSEMaxLineBytes = 256 * 1024

type inflightSSEParser struct {
	buf            []byte
	discardLine    bool
	outputChars    int
	exactInput     int
	hasExactInput  bool
	exactOutput    int
	hasExactOutput bool
}

func (p *inflightSSEParser) Feed(chunk []byte) inflightProgress {
	var progress inflightProgress
	for _, b := range chunk {
		if b == '\n' {
			if !p.discardLine && len(p.buf) > 0 {
				p.parseLine(p.buf, &progress)
			}
			p.buf = p.buf[:0]
			p.discardLine = false
			continue
		}
		if p.discardLine {
			continue
		}
		if len(p.buf) >= inflightSSEMaxLineBytes {
			p.buf = p.buf[:0]
			p.discardLine = true
			continue
		}
		p.buf = append(p.buf, b)
	}
	if !p.hasExactOutput && p.outputChars > 0 {
		progress.EstOutput = (p.outputChars + 3) / 4
	}
	return progress
}

func (p *inflightSSEParser) parseLine(raw []byte, progress *inflightProgress) {
	line := strings.TrimSpace(string(raw))
	if !strings.HasPrefix(line, "data:") {
		return
	}
	payload := strings.TrimSpace(line[len("data:"):])
	if payload == "" || payload == "[DONE]" {
		return
	}
	payloadBytes := []byte(payload)
	if !gjson.ValidBytes(payloadBytes) {
		return
	}

	ev := gjson.ParseBytes(payloadBytes)
	evType := ev.Get("type").String()

	switch evType {
	case "message_start":
		if mu := ev.Get("message.usage"); mu.IsObject() {
			total := int(mu.Get("input_tokens").Int() +
				mu.Get("cache_read_input_tokens").Int() +
				mu.Get("cache_creation_input_tokens").Int())
			if total > 0 || mu.Get("input_tokens").Exists() {
				p.exactInput = total
				p.hasExactInput = true
				progress.HasExactInput = true
				progress.ExactInput = total
			}
		}
	case "content_block_delta":
		d := ev.Get("delta")
		if d.Exists() {
			added := utf8.RuneCountInString(d.Get("text").String()) +
				utf8.RuneCountInString(d.Get("thinking").String()) +
				utf8.RuneCountInString(d.Get("partial_json").String())
			if added > 0 {
				p.outputChars += added
				progress.SawToken = true
			}
		}
	case "message_delta":
		if u := ev.Get("usage"); u.IsObject() && u.Get("output_tokens").Exists() {
			if out := int(u.Get("output_tokens").Int()); out > 0 {
				p.exactOutput = out
				p.hasExactOutput = true
				progress.HasExactOutput = true
				progress.ExactOutput = out
			}
		}
	case "response.completed", "response.incomplete":
		if ru := ev.Get("response.usage"); ru.IsObject() {
			if in := int(ru.Get("input_tokens").Int()); in > 0 {
				p.exactInput = in
				p.hasExactInput = true
				progress.HasExactInput = true
				progress.ExactInput = in
			}
			if out := int(ru.Get("output_tokens").Int()); out > 0 {
				p.exactOutput = out
				p.hasExactOutput = true
				progress.HasExactOutput = true
				progress.ExactOutput = out
			}
		}
	default:
		if strings.HasSuffix(evType, ".delta") {
			if delta := ev.Get("delta"); delta.Type == gjson.String {
				if added := utf8.RuneCountInString(delta.String()); added > 0 {
					p.outputChars += added
					progress.SawToken = true
				}
			}
		}
	}

	if delta := ev.Get("choices.0.delta"); delta.Exists() {
		added := utf8.RuneCountInString(delta.Get("content").String()) +
			utf8.RuneCountInString(delta.Get("reasoning_content").String()) +
			utf8.RuneCountInString(delta.Get("reasoning").String())
		if tc := delta.Get("tool_calls"); tc.Exists() && tc.IsArray() {
			for _, call := range tc.Array() {
				fn := call.Get("function")
				added += utf8.RuneCountInString(fn.Get("name").String())
				added += utf8.RuneCountInString(fn.Get("arguments").String())
			}
		}
		if added > 0 {
			p.outputChars += added
			progress.SawToken = true
		}
	}

	if evType != "message_delta" {
		if u := ev.Get("usage"); u.IsObject() {
			in := int(u.Get("prompt_tokens").Int())
			if in == 0 {
				in = int(u.Get("input_tokens").Int())
			}
			if in > 0 {
				p.exactInput = in
				p.hasExactInput = true
				progress.HasExactInput = true
				progress.ExactInput = in
			}
			out := int(u.Get("completion_tokens").Int())
			if out == 0 {
				out = int(u.Get("output_tokens").Int())
			}
			if out > 0 {
				p.exactOutput = out
				p.hasExactOutput = true
				progress.HasExactOutput = true
				progress.ExactOutput = out
			}
		}
	}

	if timings := ev.Get("timings"); timings.IsObject() {
		if in := int(timings.Get("prompt_n").Int() + timings.Get("cache_n").Int()); in > 0 {
			p.exactInput = in
			p.hasExactInput = true
			progress.HasExactInput = true
			progress.ExactInput = in
		}
		if out := int(timings.Get("predicted_n").Int()); out > 0 {
			p.exactOutput = out
			p.hasExactOutput = true
			progress.HasExactOutput = true
			progress.ExactOutput = out
		}
	}
}

type inflightResponseWriter struct {
	http.ResponseWriter
	tracker     *inflightTracker
	id          string
	wroteHeader bool
	sse         *inflightSSEParser
}

func (w *inflightResponseWriter) WriteHeader(statusCode int) {
	// Forward 1xx interim responses (e.g. 100 Continue) without treating them
	// as the final status.
	if swaputil.IsInformationalStatus(statusCode) {
		w.ResponseWriter.WriteHeader(statusCode)
		return
	}
	if w.wroteHeader {
		return
	}
	w.wroteHeader = true
	ct := strings.ToLower(w.Header().Get("Content-Type"))
	ce := strings.TrimSpace(w.Header().Get("Content-Encoding"))
	if strings.Contains(ct, "text/event-stream") && ce == "" {
		w.sse = &inflightSSEParser{}
	}
	w.tracker.SetResponseHeaders(w.id, w.Header())
	w.ResponseWriter.WriteHeader(statusCode)
}

func (w *inflightResponseWriter) Write(data []byte) (int, error) {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	n, err := w.ResponseWriter.Write(data)
	var progress inflightProgress
	if w.sse != nil && n > 0 {
		progress = w.sse.Feed(data[:n])
	}
	w.tracker.AddResponseProgress(w.id, n, progress)
	return n, err
}

// MarkStatus forwards a recorded-only status to the wrapped writer. The
// tracker records bytes and headers rather than a status code, so there is
// nothing to update here.
func (w *inflightResponseWriter) MarkStatus(code int) {
	if marker, ok := w.ResponseWriter.(swaputil.StatusMarker); ok {
		marker.MarkStatus(code)
	}
}

// WroteHeader reports whether a response status reached the client.
func (w *inflightResponseWriter) WroteHeader() bool { return w.wroteHeader }

func (w *inflightResponseWriter) Flush() {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	if flusher, ok := w.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

func (w *inflightResponseWriter) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	if hijacker, ok := w.ResponseWriter.(http.Hijacker); ok {
		return hijacker.Hijack()
	}
	return nil, nil, fmt.Errorf("underlying ResponseWriter does not support hijacking")
}

// CreateInflightMiddleware returns middleware that tracks model-dispatched
// requests until downstream handling completes.
func CreateInflightMiddleware(t *inflightTracker, cfg config.Config) chain.Middleware {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if swaputil.ShouldIgnoreWebsocket(r, cfg) {
				next.ServeHTTP(w, r)
				return
			}

			ctx, cancel := context.WithCancel(r.Context())
			defer cancel()

			r = r.WithContext(ctx)
			id := t.Add(r, cancel)
			defer t.Remove(id)

			next.ServeHTTP(&inflightResponseWriter{ResponseWriter: w, tracker: t, id: id}, r)
		})
	}
}

// CreateUpstreamInflightMiddleware tracks /upstream/<model>/<path> requests
// only when the stripped upstream path is one of the model-dispatched
// inference endpoints.
func CreateUpstreamInflightMiddleware(t *inflightTracker, cfg config.Config) chain.Middleware {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !strings.HasPrefix(r.URL.Path, "/upstream/") {
				next.ServeHTTP(w, r)
				return
			}
			r = markInflightStart(r)

			_, _, remainingPath, found := swaputil.FindModelInPath(cfg, strings.TrimPrefix(r.URL.Path, "/upstream"))
			if !found || !isModelDispatchedRequest(r.Method, remainingPath) {
				next.ServeHTTP(w, r)
				return
			}

			if _, err := swaputil.FetchContext(r, cfg); err != nil {
				next.ServeHTTP(w, r)
				return
			}
			if swaputil.ShouldIgnoreWebsocket(r, cfg) {
				next.ServeHTTP(w, r)
				return
			}
			populateUpstreamRequestMetrics(r, cfg.MaxRequestBodyBytes())

			ctx, cancel := context.WithCancel(r.Context())
			defer cancel()

			r = r.WithContext(ctx)
			tracked := r.Clone(ctx)
			tracked.URL.Path = remainingPath
			id := t.Add(tracked, cancel)
			defer t.Remove(id)

			next.ServeHTTP(&inflightResponseWriter{ResponseWriter: w, tracker: t, id: id}, r)
		})
	}
}

func populateUpstreamRequestMetrics(r *http.Request, maxBytes int64) {
	if r.Method != http.MethodPost || r.Body == nil {
		return
	}
	data, ok := swaputil.ReadContext(r.Context())
	if !ok || data.ReqBytes > 0 {
		return
	}
	if maxBytes <= 0 {
		maxBytes = config.Config{}.MaxRequestBodyBytes()
	}
	if r.ContentLength > maxBytes {
		data.ReqBytes = r.ContentLength
		*r = *r.WithContext(swaputil.SetContext(r.Context(), data))
		return
	}
	bodyBytes, err := io.ReadAll(io.LimitReader(r.Body, maxBytes+1))
	if err != nil {
		return
	}
	if int64(len(bodyBytes)) > maxBytes {
		r.Body = io.NopCloser(io.MultiReader(bytes.NewReader(bodyBytes), r.Body))
		if r.ContentLength > 0 {
			data.ReqBytes = r.ContentLength
		} else {
			data.ReqBytes = int64(len(bodyBytes))
		}
		*r = *r.WithContext(swaputil.SetContext(r.Context(), data))
		return
	}
	r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
	data.ReqBytes = int64(len(bodyBytes))
	if strings.Contains(r.Header.Get("Content-Type"), "application/json") {
		data.EstInputTokens = swaputil.EstimateJSONInputTokens(bodyBytes)
	}
	*r = *r.WithContext(swaputil.SetContext(r.Context(), data))
}

func isModelDispatchedRequest(method, path string) bool {
	switch method {
	case http.MethodPost:
		for _, p := range modelPostJSONRoutes {
			if p == path {
				return true
			}
		}
		for _, p := range modelPostFormRoutes {
			if p == path {
				return true
			}
		}
	case http.MethodGet:
		for _, p := range modelGetRoutes {
			if p == path {
				return true
			}
		}
	}
	return false
}
