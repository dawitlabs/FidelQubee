.PHONY: help install install-train check lint format typecheck test test-cov clean env-report \
	am om am-lora om-lora chat chat-lora web demo model-check model-info eval logs download-model download-voices download-speech

UV ?= uv
# --no-sync: the CPU torch stack is installed by install-train, outside the lock
PY ?= $(UV) run --no-sync python
FQ = $(PY) src/07_app/fq.py
BEAMS ?= 2
# Empty: torch's default, one thread per physical core. The 8-bit translator is
# faster that way than with one per hyperthread (nproc): 1.7 s against 2.2 s a
# sentence, measured on a 2-core, 4-thread laptop. THREADS=4 to override.
THREADS ?=
OPTS = --beams $(BEAMS) $(if $(THREADS),--threads $(THREADS))
ADAPTER ?= experiments/round06-nllb-lora-r8-pilot-b/adapter
MODEL_REVISION = f8d333a098d19b4fd9a8b18f94170487ad3f821d
# Keep in step with VOICES in src/fidelqubee/inference/speech.py.
VOICE_AMH_REVISION = e366aee5e22a72b9a3333e081ddafb234538d9bb
VOICE_ORM_REVISION = 487e44363b7b3e1b6eea1deeeeb77fd8eb89e1c8
# Keep in step with RECOGNIZER in src/fidelqubee/inference/recognition.py.
SPEECH_REVISION = 3d33597edbdaaba14a8e858e2c8caa76e3cec0cd
VOICE_FILES = config.json model.safetensors special_tokens_map.json tokenizer_config.json vocab.json
PORT ?= 6006
WEB_PORT ?= 7860
need-text = $(if $(T),,$(error give a sentence: make $@ T="..."))
NICE ?= nice -n 19

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

install: ## Install core + metrics + dev tooling (no PyTorch)
	$(UV) sync --extra eval --group dev

check: lint format typecheck test ## Run every gate CI runs

lint: ## Lint with ruff
	$(UV) run ruff check src tests

format: ## Verify formatting without rewriting
	$(UV) run ruff format --check src tests

format-fix: ## Rewrite formatting in place
	$(UV) run ruff format src tests

typecheck: ## Strict type check with mypy
	$(UV) run mypy

test: ## Run unit tests (integration tests deselected)
	$(NICE) $(UV) run pytest -m "not integration"

test-cov: ## Unit tests with coverage
	$(NICE) $(UV) run pytest -m "not integration" --cov --cov-report=term-missing

env-report: ## Regenerate the measured environment report
	$(UV) run python src/tools/environment_report.py

clean: ## Remove caches and build output
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist htmlcov .coverage
	find . -type d -name __pycache__ -not -path './.git/*' -exec rm -rf {} +

install-train: ## Install the CPU training stack (never `uv sync --extra train`)
	@echo "uv sync --extra train pulls the CUDA torch build and several GB of"
	@echo "nvidia-* wheels onto a machine with no GPU. Installing CPU wheels."
	$(UV) pip install --index-strategy unsafe-best-match \
		--extra-index-url https://download.pytorch.org/whl/cpu \
		"torch>=2.15.0" "transformers>=5.26.0" "peft>=0.22.0" \
		"accelerate>=1.16.0" "sentencepiece>=0.2.3" "tensorboard>=2.22.0" \
		"sacrebleu>=2.6.0" "protobuf>=7.36.2" "gradio>=6.33.0" "uroman>=1.3.1"

am: ## Translate Amharic to Afaan Oromoo: make am T="ሰላም ለሁላችሁ"
	$(need-text)
	$(FQ) amharic "$(T)" $(OPTS)

om: ## Translate Afaan Oromoo to Amharic: make om T="Akkam jirtu?"
	$(need-text)
	$(FQ) oromo "$(T)" $(OPTS)

am-lora: ## Same as am, through the trained LoRA adapter
	$(need-text)
	$(FQ) amharic "$(T)" $(OPTS) --adapter $(ADAPTER)

om-lora: ## Same as om, through the trained LoRA adapter
	$(need-text)
	$(FQ) oromo "$(T)" $(OPTS) --adapter $(ADAPTER)

chat: ## Load the model once, then type sentences; /am /om switch direction, /quit
	$(FQ) chat $(OPTS)

chat-lora: ## Same as chat, through the trained LoRA adapter
	$(FQ) chat $(OPTS) --adapter $(ADAPTER)

web: ## Translate in the browser with our LoRA adapter if present, http://127.0.0.1:7860
	$(PY) src/07_app/translate_web.py $(OPTS) --port $(WEB_PORT) \
		$(if $(wildcard $(ADAPTER)),--adapter $(ADAPTER))

demo: ## Translate a greeting and a FLORES-200 dev sentence (dev:115) both ways
	$(FQ) amharic "ሰላም ለሁላችሁ" "በኢቤይ ታሪክ ትልቁ ንብረት ነው።" $(OPTS)
	$(FQ) oromo "Akkam jirtu?" "Seenaa eBay keessatti argannoo guddaadha." $(OPTS)

model-check: ## Verify the downloaded model files against their published digests
	$(FQ) inspect

model-info: ## Print the model, revision, parameter counts and library versions
	$(FQ) metadata $(OPTS)

eval: ## Score the saved 40-sentence devtest predictions, with 95% intervals
	$(FQ) score --split devtest --limit 40 --direction "amh_Ethi->gaz_Latn" $(OPTS) --bootstrap
	$(FQ) score --split devtest --limit 40 --direction "gaz_Latn->amh_Ethi" $(OPTS) --bootstrap

logs: ## TensorBoard loss curves of the pilot run, http://localhost:6006 (PORT=...)
	$(UV) run --no-sync tensorboard --logdir experiments/round06-nllb-lora-r8-pilot-b/logs --port $(PORT)

download-model: ## Download the pinned NLLB-200 checkpoint (about 2.5 GB, once)
	$(UV) run --no-sync hf download facebook/nllb-200-distilled-600M \
		config.json generation_config.json tokenizer.json tokenizer_config.json \
		special_tokens_map.json sentencepiece.bpe.model pytorch_model.bin \
		--revision $(MODEL_REVISION)

download-voices: ## Download the two pinned MMS voices that read translations aloud (about 290 MB, once)
	$(UV) run --no-sync hf download facebook/mms-tts-amh $(VOICE_FILES) --revision $(VOICE_AMH_REVISION)
	$(UV) run --no-sync hf download facebook/mms-tts-orm $(VOICE_FILES) --revision $(VOICE_ORM_REVISION)

download-speech: ## Download the pinned MMS speech recognizer and its two adapters (about 3.9 GB, once)
	$(UV) run --no-sync hf download facebook/mms-1b-all config.json model.safetensors \
		preprocessor_config.json special_tokens_map.json tokenizer_config.json vocab.json \
		adapter.amh.safetensors adapter.orm.safetensors --revision $(SPEECH_REVISION)
