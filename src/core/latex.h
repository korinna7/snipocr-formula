// plus-M vocabulary, token decoding and UniMER LaTeX post-processing.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include "model_config.h"
#include "util.h"

std::vector<std::string> LoadVocab(const fs::path& path);
std::u32string Utf8ToU32(const std::string& s);
// Ids 0..special_max_id (added tokens: BOS, PAD, EOS, ...) are dropped from the text.
std::string DecodeRaw(const std::vector<std::string>& vocab,
                      const std::vector<int64_t>& tokens, int64_t special_max_id);
std::string UnimerPostProcess(const std::string& text);
// DecodeRaw + the post-process named by cfg.postprocess (only "unimer_latex" exists; the name
// is checked when the config is loaded).
std::string DecodeTokens(const std::vector<std::string>& vocab,
                         const std::vector<int64_t>& tokens, const FormulaModelConfig& cfg);

struct InlinePunct {
  std::string leading;
  std::string body;
  std::string trailing;
};

// Splits top-level leading / trailing sentence punctuation (, . ; : ! ?) out of an inline LaTeX
// string without touching escaped commands, ellipses, braces, primes or quotes.
InlinePunct SplitInlineEdgePunct(const std::string& latex);
