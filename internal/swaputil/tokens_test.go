package swaputil

import (
	"strings"
	"testing"
)

func TestEstimateJSONInputTokens(t *testing.T) {
	tests := []struct {
		name string
		body string
		want int
	}{
		{
			name: "empty",
			body: "",
			want: 0,
		},
		{
			name: "invalid json",
			body: "{not json",
			want: 0,
		},
		{
			name: "openai messages",
			body: `{"model":"m1","messages":[{"role":"system","content":"12345678"},{"role":"user","content":"abcdefgh"}]}`,
			want: 4, // 16 chars -> 4
		},
		{
			name: "anthropic system blocks and tools",
			body: `{"model":"m1","system":[{"type":"text","text":"1234"}],"messages":[{"role":"user","content":[{"type":"text","text":"5678"}]}],"tools":[{"name":"t"}]}`,
			want: (4 + 4 + len(`[{"name":"t"}]`) + 3) / 4,
		},
		{
			name: "skips base64 image data",
			body: `{"model":"m1","messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image","source":{"type":"base64","data":"` + strings.Repeat("A", 50000) + `"}}]}]}`,
			want: 1001, // 2 chars -> 1 token + 1000 image tokens
		},
		{
			name: "skips data uri image_url",
			body: `{"model":"m1","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,` + strings.Repeat("B", 20000) + `"}}]}]}`,
			want: 1000,
		},
		{
			name: "responses api input",
			body: `{"model":"m1","instructions":"1234","input":[{"role":"user","content":[{"type":"input_text","text":"5678"}]}]}`,
			want: 2,
		},
		{
			name: "fallback to raw body length",
			body: `{"model":"m1","custom":"abcd"}`,
			want: (len(`{"model":"m1","custom":"abcd"}`) + 3) / 4,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := EstimateJSONInputTokens([]byte(tc.body)); got != tc.want {
				t.Errorf("EstimateJSONInputTokens() = %d, want %d", got, tc.want)
			}
		})
	}
}
