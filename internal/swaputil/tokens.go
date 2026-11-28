package swaputil

import (
	"strings"
	"unicode/utf8"

	"github.com/tidwall/gjson"
)

const estImageTokens = 1000

// EstimateJSONInputTokens estimates prompt token count (~4 chars/token) from
// an OpenAI, Anthropic, or llama.cpp JSON request body while avoiding inflating
// base64 image payloads.
func EstimateJSONInputTokens(body []byte) int {
	if len(body) == 0 || !gjson.ValidBytes(body) {
		return 0
	}

	root := gjson.ParseBytes(body)
	chars := 0
	images := 0

	collectContentChars(root.Get("system"), &chars, &images)
	collectContentChars(root.Get("instructions"), &chars, &images)
	collectMessagesChars(root.Get("messages"), &chars, &images)
	collectInputChars(root.Get("input"), &chars, &images)
	collectContentChars(root.Get("prompt"), &chars, &images)

	if tools := root.Get("tools"); tools.Exists() && tools.IsArray() && len(tools.Array()) > 0 {
		chars += utf8.RuneCountInString(tools.Raw)
	}
	if tc := root.Get("tool_choice"); tc.Exists() && tc.Type != gjson.Null {
		chars += utf8.RuneCountInString(tc.Raw)
	}

	if chars == 0 && images == 0 {
		chars = len(body)
	}

	tokens := images * estImageTokens
	if chars > 0 {
		tokens += (chars + 3) / 4
	}
	return tokens
}

func collectMessagesChars(messages gjson.Result, chars, images *int) {
	if !messages.Exists() || !messages.IsArray() {
		return
	}
	for _, msg := range messages.Array() {
		collectContentChars(msg.Get("content"), chars, images)
		collectContentChars(msg.Get("reasoning_content"), chars, images)
		collectContentChars(msg.Get("reasoning"), chars, images)
		if name := msg.Get("name"); name.Type == gjson.String {
			*chars += utf8.RuneCountInString(name.String())
		}
		if tc := msg.Get("tool_calls"); tc.Exists() && tc.IsArray() {
			for _, call := range tc.Array() {
				fn := call.Get("function")
				if fn.Exists() {
					if name := fn.Get("name"); name.Type == gjson.String {
						*chars += utf8.RuneCountInString(name.String())
					}
					if args := fn.Get("arguments"); args.Type == gjson.String {
						*chars += utf8.RuneCountInString(args.String())
					}
				}
			}
		}
	}
}

func collectInputChars(input gjson.Result, chars, images *int) {
	if !input.Exists() || input.Type == gjson.Null {
		return
	}
	if input.Type == gjson.String {
		*chars += utf8.RuneCountInString(input.String())
		return
	}
	if !input.IsArray() {
		return
	}
	for _, item := range input.Array() {
		switch item.Type {
		case gjson.String:
			*chars += utf8.RuneCountInString(item.String())
		case gjson.JSON:
			if item.IsObject() {
				collectContentChars(item.Get("content"), chars, images)
				collectContentChars(item.Get("text"), chars, images)
				collectContentChars(item.Get("arguments"), chars, images)
				collectContentChars(item.Get("output"), chars, images)
				collectContentChars(item.Get("summary"), chars, images)
			} else {
				collectContentChars(item, chars, images)
			}
		}
	}
}

func collectContentChars(val gjson.Result, chars, images *int) {
	if !val.Exists() || val.Type == gjson.Null {
		return
	}
	if val.Type == gjson.String {
		s := val.String()
		if strings.HasPrefix(s, "data:image/") {
			*images++
			return
		}
		*chars += utf8.RuneCountInString(s)
		return
	}
	if val.IsArray() {
		for _, item := range val.Array() {
			collectContentChars(item, chars, images)
		}
		return
	}
	if !val.IsObject() {
		return
	}

	blockType := val.Get("type").String()
	switch blockType {
	case "image", "image_url", "input_image":
		*images++
		return
	}
	if val.Get("source.type").String() == "base64" {
		*images++
		return
	}

	for _, field := range []string{"text", "thinking", "content", "input", "partial_json", "arguments", "name"} {
		if sub := val.Get(field); sub.Exists() {
			collectContentChars(sub, chars, images)
		}
	}
}
