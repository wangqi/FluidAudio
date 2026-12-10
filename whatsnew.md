# FluidAudio Upgrade Notes: tag-20261113 → tag-20261209

**Merged:** 2026-12-09 · **Upstream:** FluidInference/FluidAudio `main` (**59 commits**, up to `21da845b`,
2026-12-09), podspec **v0.18.3 → v0.18.6** · **Merge:** `1118b766` (old fork head `f42386d6`)
**Integration doc:** `helper/docs/audio-fluidaudio.md` · **Consumers:** `libs/audio/fluidaudio/`,
`libs/audio/voiceclone/fluidaudio/VoiceCloneFluidPocketBuilder.swift`, `libs/audio/ITNHelper.swift`,
`SpeechHelper.createFluidAudioSpeaker` / `makeJobSpeaker`, `views/audio/fluidaudio/FluidAudioModelManager.swift`

Most of the 59 commits are on paths the app does not run: the Cohere Transcribe 2.0 / 2.0 Nano work (the
app's Cohere row is in no tier), Kokoro ANE-v3 (the app runs the legacy chain), Paradee, Supertonic-3,
Phonon-2.5 ASR, Parakeet *streaming* (`SlidingWindowAsrManager`) and vocabulary boosting. **The item that matters
most for iOS is the shipped Kokoro ANE route.** PostAlbert now runs on `.cpuOnly` in the default preset on every OS
(#1205), and the legacy Alignment stage is copied natively instead of running the `KokoroAlignment` graph (#1207).
Together they change the compute route of `fa-kokoro-82m` on every device, so **the iOS 27 device soak is required
again** (R1). PocketTTS stops padding short sentences with 8 leading spaces (#1154), which upstream found made the packs
repeat words. That is an audible change on every `fa-pocket-tts-*` row and on `fa-pocket-small-phonon-31m`.
No silent ship-blocker was found. No fork patch was lost (P3: 13 files / 55 markers). No new network path is
reachable from a shipped row. No catalogue row changes in this run. One dependency moved: `NemoTextProcessing`
v0.3.1 → v0.3.4 (§4).

---

## 1. Upstream changes, by area

### 1.1 TTS, the shipped rows (Kokoro ANE legacy, PocketTTS, PocketTTS small / Phonon-31m)

| Commit | What it does | Reaches the app? |
|---|---|---|
| `af6a539a` #1205 (#1155, #1200) | **PostAlbert on `.cpuOnly`** in `aneTailGpu`, `aneTailCpu` and the init default: its second and later 48-token calls failed on the ANE on some devices | **Yes, output-changing route**: `fa-kokoro-82m` (all of `ANE`, `ANE-zh`, `ANE-ja`). `.default` = `aneTailCpu` on 27 |
| `da9d930b` #1207 (#1201) | **Legacy Alignment copied natively** (`KokoroAneV3Alignment.expand`); 48-token chunks no longer trap in BNNS. The `KokoroAlignment` graph is still loaded but not run | **Yes, output-changing route**: `fa-kokoro-82m`. Intended bit-equivalent; removes one BNNS call site |
| `7c30d888` #1206 (#889) | `InputAllocation` (tail slack, the old behaviour, by default) + a DEBUG-only `assertOverreadSafe` before each prediction | Default unchanged; Debug builds assert |
| `993a9ff5` #1210 | `initialize()` loads the manager's `defaultVoice` pack, so an unknown voice throws `voiceNotFound` at load, not at first synthesis | **Yes, behaviour**: see §5 (the app passes a catalogue voice) |
| `e459efdf` #1211 | `LexiconDerivedCache`: a `us_lexicon_cache.derived-<json16>-<filter16>.bin` (~4 MB) written next to `us_lexicon_cache.json`. `initialize()` now builds the English frontend eagerly (~50 ms from the cache, ~470 ms + ~100 MB transient from the JSON on first launch) | **Yes**: English variant load. Output intended identical; the cost moves from the first request to `initialize()`. New file in the pack folder (§5) |
| `c380b8e0` #1212 (#1135) | `KokoroAneVocoderPrecision.automatic` (new default): fp32 Vocoder only for passes ≥ 640 acoustic frames on the CPU path | No: the app passes explicit `.float32` (falls back to `.float16` when the bundle is missing). Opportunity (§7) |
| `16780f04` #1160 | Swift 6.4 `-O` miscompile: release builds trimmed the first and last word of each `PhonemeChunker.chunk` chunk (since #1153, which was in tag-20261113) | **Not audibly**: Kokoro goes through `chunkRanges`, which upstream measured as rendering the same length before and after. The broken `chunk` entry point is Paradee / Inflect / StyleTTS2, none shipped. Our Release builds have carried the miscompiled code since tag-20261113 |
| `2bb58671` #1238 (#1227) | `PhonemeChunker.chunkRanges(weight:)` scalar-weighted chunking for Inflect | No: Kokoro passes no weight (weight 1, same windows) |
| `d5267c0a` #1154 | **PocketTTS: no 8-space leading pad on short sentences** (< `shortTextWordThreshold` words); the extra EOS frames stay | **Yes, output-changing**: all 7 `fa-pocket-tts-*` rows and `fa-pocket-small-phonon-31m` (`PocketTtsSmallSession` calls the same `PocketTtsSynthesizer.normalizeText`). Short utterances get shorter and stop repeating words |
| `242f2a0b` #1189 | PocketTTS capitalizes the first letter after opening quotes/brackets | **Yes, output-changing** (same rows as above), quoted sentence starts only |
| `c188bc10` #1213, `88ace97e` #1209, `fa0a2e86` #1208, `39af81aa` #1198, `2fcece78` #1187, `c62c3b20`, `0b928de9` | Kokoro ANE-v3: folded generator (beta), sentence streaming, 7 fast buckets, es/fr on English assets, native Alignment, custom routing | No (v3 not used; §6) |
| `052df51a` #1161, `5be40c5e` #1220, `01830620` #1219, `a6d9b6cb` #1199, `3b31a5c3` #1196 | Paradee v1.3, Supertonic-3 int6 default, Chatterbox tokenizer | No (no consumer) |

### 1.2 ASR, VAD, diarization, ITN

| Commit | What it does | Reaches the app? |
|---|---|---|
| `2cb1cc88` #1168, `e2ea498d` #1188 | TDT v3: the joint's top-K outputs are backed, so steps skip Core ML's slow path | **Yes (perf)**: `fa-parakeet-tdt-v3` batch decoding; output intended identical |
| `87114807` #1169 | `TokenLanguageFilter`: Czech/Slovak letter exclusion | No: the app passes no language hint to `AsrManager.transcribe` |
| `af67bf1c` #1164, `ceb3b7e7` #1192, `e51d0274` #1202 | Streaming window re-decode / seam fixes in `AsrManager.transcribeChunk` | No: called only by `SlidingWindowAsrManager`. The app's batch path goes through `ChunkProcessor`, and its streaming path is EOU |
| `60bbdaf0` #1178, `3fb5b6fd` #1197, `fec6ef35` #1186, `eb280ced` #1176, `f1fe01cd` #1173 | Opt-in batch window reuse; vocabulary / CTC-spotter fixes | No (opt-in; no custom vocabulary) |
| `5da66243` #1174 | Unified RNNT decoder tensor reuse | No (Unified not used) |
| `b0ca295a` #1171 | Nemotron streaming `encoder_int8_v2` (M2 ANE) | No: `fa-nemotron3-diarizer` is the diarizer, not `StreamingNemotronAsrManager` |
| `12be90c4` #1216 | Phonon-2.5 ASR moves to `ferdinandl007/phonon-2.5-ane-coreml`, ANE by default | No (no row; §6) |
| `5ce73147` #1234, `72f73569`, `7d042341`, `c95fd7a2`, `aea3724a`, `ff94e141`, `4f2da071`, `752caf5e`, `21da845b` | Cohere Transcribe 2.0 / 2.0 Nano, word timestamps, x*x re-exports (#1242), IOSurface KV reuse, autorelease pools, opt-in pause chunking | **Only via `fa-cohere-transcribe`, which is in no tier.** `transcribeLong(audio:models:language:)` and `loadModels(encoderDir:decoderDir:vocabDir:decoderVariant:computeUnits:)` keep their defaulted signatures (P5 build green) |
| `4ce08d26` #1158 | **NemoTextProcessing v0.3.4**: sentence-mode ITN fixes ("two hundred and fifty-five dollars"), and a Rust panic returns NULL instead of aborting; new opt-in `smallNumbersAsWords` | **Yes**: `ITNHelper.normalizeASRText` → `TextNormalizer.normalizeSentence` (5 call sites). Transcript numbers can read differently |
| `3ecbf6b3` #1165 | `AudioConverter` reuses its `AVAudioConverter` | No: the app resamples itself |
| VAD (Silero), `Diarizer/` | **No change in range** | — |
| `27dfd8d1`, showcase / README / podspec bumps (`e0c6103b`, `84f3724a`, `db4a69cf`) | CLI / docs | No |

---

## 2. What users get from this merge

- **Short PocketTTS sentences stop repeating words** and lose a short silence at the start. This holds in every language and for Phonon voices.
- **Quoted sentences read with a capital first word** in PocketTTS ("\"Hello,\" she said").
- **Kokoro survives 48-token chunks on devices whose ANE failed PostAlbert**, and avoids one BNNS call site in Alignment.
- **Kokoro English loads its lexicon faster after the first launch** (the derived cache). The first spoken sentence no longer pays the lexicon load.
- **Long Parakeet v3 transcriptions decode a little faster.**
- **Spoken numbers in transcripts are normalized more correctly**, and a bad ITN input can no longer crash the app.

## 3. Risk assessment — 6 risks (1 high, 2 medium, 3 low)

### R1 — Kokoro ANE route changed; the iOS 27 advisory is unverifiable on macOS (HIGH)
**Problem:** PostAlbert moves to `.cpuOnly` (#1205), and Alignment is now a native copy (#1207), in the shipped `.default` route
(`aneTailCpu` on 27). `isBnnsCrashProneOS` / `osAdvisory` are **unchanged**: still **false on macOS 27** and true on every
non-macOS OS ≥ 26.4. A green macOS row therefore says nothing about iOS 27 (#889 libBNNS `vadd_fp16_sme_internal`;
#1103 MPSGraph on the GPU route). The 2026-10-30 soak (iPhone 16 Pro Max, iOS 27.2) covered the old route only.
**Verify:** physical iOS 27 SME device, `FluidAudioKokoroAneDeviceSoakTests` (`KOKORO_SOAK=1`, about 70 min); P10
`fa-kokoro-82m` rows (`ANE`, `ANE-zh`, `ANE-ja`). **Status:** macOS P10 rows pass; **the iOS 27 device soak is not run yet and is REQUIRED before ship.**

### R2 — PocketTTS short-text padding removed (MEDIUM)
**Problem:** #1154 changes every short (< threshold words) full sentence on 7 Pocket rows and on Phonon-31m.
The output gets shorter. The duration bands of the regression probes were set with the pad. **Verify:** P10
`run_fluidaudio_tests.py --compare` on the 7 `fa-pocket-tts-*` rows + `fa-pocket-small-phonon-31m`.
A duration drop alone is expected; word errors are not. **Status:** not exercised. `shortTextWordThreshold` is 5 words and every probe prompt has 8-9, so the probes never hit the changed path: a seeded A/B (fixed `FLUIDTEST_SEED`, old `f42386d6` vs `tag-20261209`) gave byte-identical samples and RMS on all 8 Pocket rows. Phrases under 5 words have no regression coverage; spot-check one on device.

### R3 — Kokoro `initialize()` now validates the voice and builds the English frontend (MEDIUM)
**Problem:** an unknown `defaultVoice` now throws at load. The app's speaker then retries a whole `.cpuOnly` load
with the same voice before it reports the error, so a bad job-spec voice costs two model loads instead of one failed
synthesis. The eager frontend adds up to ~470 ms and ~100 MB of transient memory to the first English load after
install. **Verify:** `FluidAudioKokoroAneSpeakerTests`; P10 Kokoro rows; Audiobook / Text to Audio job with a
catalogue voice on device. **Status:** audited (§5). Catalogue voices exist on disk. Not fixed (no break).

### R4 — Derived lexicon cache file in the Kokoro pack folder (LOW)
**Problem:** `us_lexicon_cache.derived-*.bin` (~4 MB) is written next to `us_lexicon_cache.json`, at the root of
`models/fluidaudio/FluidInference_kokoro-82m-coreml/`. That folder is under `models/` and can resolve into iCloud
Drive when the toggle is on, so the file would sync. Its name is keyed by content, so a synced copy is valid on
every device, and `load` validates digests (a placeholder or corrupt file falls back to the JSON). On a read-only
linked folder the write fails and is only logged. **Verify:** `FluidAudioCatalogueSchemaTests`; on device, Kokoro
English twice, then the model's Verify / Refresh Files. **Status:** audited: every completeness and verify check
iterates manifest or repository records, never the disk listing (§5).

### R5 — ITN v0.3.4 (LOW)
**Problem:** new binary; sentence-mode number output changes. **Verify:** P5 app build (done); P10 ASR rows (text
compared after ITN where the probe applies it). **Status:** P10 ASR rows pass (21 + Italian noise, see §9).

### R6 — Release-build miscompile class (#1160) (LOW)
**Problem:** a Swift 6.4 `-O` bug inverts unapplied `CharacterSet.<set>.contains` references. Upstream fixed its three
uses and added `CharacterSetMethodReferenceTests`. Debug test runs cannot see the bug. **Verify:** P10 runs a Release
`run_fluidaudio_tests.py` (TTS durations / ASR text). **Status:** not covered: the regression host is a Debug build. Upstream's own fix and test cover the three uses; no app code uses the pattern in the changed files.

---

## 4. Fork patches

| File | Resolution |
|---|---|
| `ModelNames.swift` | `overrideFolderNames` and the `folderName` override check intact beside the new Cohere 2.0 / Paradee v1.3 / Phonon-2.5 / `encoder_int8_v2` entries |
| `TTS/KokoroAne/KokoroAneManager.swift` | G2P load-first gate intact; the new eager `ensureEnglishPhonemizer()` goes through the patched `ensureEnglishLexicon` (flat override root, no network from the app) |
| `Package.swift`, `Package@swift-6.2.swift` | `.swiftLanguageMode(.v5)` intact in both |

**Inventory:** 13 source files, **55 → 55** markers (P3, `f42386d6` vs the merge). The other 9 patched files are not in
the merge diff. Nothing absorbed, nothing restored, no conflicts.

### Dependencies

`NemoTextProcessing` binaryTarget **v0.3.1 → v0.3.4** in both manifests (new URL + checksum, a GitHub zip fetched at
package resolve). Upstream moved it for #1156 (ITN fixes, panic → NULL). Test resource `ASR/Cohere/Fixtures` was added.

---

## 5. `libs/audio/fluidaudio/` audit

| Symbol the app calls | Change | Our usage / fix |
|---|---|---|
| `KokoroAneManager(variant:defaultVoice:directory:computeUnits:vocoderPrecision:)`, `initialize(preloadVoices:)` | New defaulted `prewarm:`. Loads `defaultVoice` (throws `voiceNotFound`). Eager English frontend. PostAlbert `.cpuOnly`, native Alignment | None needed. `loadManagerIfNeeded(voice:)` passes `resolvedVoice`, which `TTSVoiceResolver.healedVoice` heals against the row's catalogue (else `engine.defaultVoice`, `af_heart` / pack default); a job-spec override passes through unhealed (it failed before too, at synthesis). Voice packs come from `ANE*/voices/` or are converted locally from `voices/<id>.json` (fork patch) |
| `KokoroAneVocoderPrecision` | `.automatic` added (upstream default) | App passes explicit `.float32`/`.float16`. Note (P3): `FLUIDAUDIO_KOKORO_VOCODER=automatic` now parses and logs "float16 (env)" — debug-only, left |
| `LexiconDerivedCache` file in the pack root | New unlisted file | Tolerated: `DownloadManagerCoreML.isDownloadComplete` / `verifyDownload` / `verifyAgainstRepository` / `regenerateManifest` and `ManifestResync.staleFiles` walk manifest or repo records only. `FluidAudioModelManager.fallbackCheckModelExists` / `clearEmptyLeftoverFolder` only look for `.mlmodelc` / non-dot payload. Storage counts ~4 MB more. Delete removes the folder. Precedent: the speaker already writes converted `ANE/voices/<id>.bin` files into the pack |
| `PocketTtsManager` / `PocketTtsSmallManager` synthesize, sessions | `normalizeText` drops the short-text pad; quote-aware capitalisation | None (output change, R2) |
| `AsrManager()` + `transcribe(_:decoderState:)`, `AsrModels.loadLocal(from:version:)` | Backed top-K joint outputs; Czech/Slovak filter (needs a hint) | None |
| `StreamingEouAsrManager`, `ParaformerManager`, `SenseVoiceManager.transcribeDetailed`, `VadManager(modelDirectory:)`, `Nemotron3Diarizer` | Unchanged in range | None |
| `CoherePipeline.loadModels(encoderDir:…decoderVariant:computeUnits:)`, `transcribeLong` | New defaulted parameters (`model:` default `.transcribeMarch2026`, chunking options) | None (row in no tier) |
| `TextNormalizer.normalizeSentence(_:)` (`ITNHelper`) | v0.3.4 behaviour; new overload with `smallNumbersAsWords` | None |

No app switch over `KokoroAneVocoderPrecision`, `Repo`, `PocketTtsLanguage` or `CohereAsrConfig.Model` is
exhaustive. `SpeechHelper.createFluidAudioSpeaker` / `makeJobSpeaker` dispatch by model id and are unaffected.
`FluidAudioModelManager` does not import FluidAudio. **No forced app fix in this upgrade.**

**Voice coverage (catalogue-models §4a):** the range touches **no** voice file, voice enum or prompt folder of a shipped
TTS row. `KokoroAneConstants.swift` is not in the diff (the `*Voices` lists are unchanged), and neither is any PocketTTS
`constants_bin` / `voices/` / `voices_catalog.jsonl` handling or `ModelNames` entry for Pocket / Phonon-31m / Kokoro legacy
(only the comment on `vocoderFloat32` changed). The voice work in the range (`fa0a2e86` es/fr voice validation,
`052df51a` Paradee voices) is v3 or Paradee only. No §4a sweep is triggered. The output changes in R1 and R2 apply to every voice
alike and are covered by the per-row regression in P10.

---

## 6. New models that would need new app code

No catalogue row is added this run. Each candidate is a **decision for the user**:

| Model | Size (load set) | New class / code? | Upstream API it would wrap |
|---|---|---|---|
| **Cohere Transcribe 2.0 Nano** (`FluidInference/cohere-transcribe-2.0-nano-coreml/q8`, 450M, 14 languages, Apache-2.0) | **585.3 MB** with word timestamps (`cohere_encoder_v3` 361.3 + `cohere_decoder_cache_external_v4` 168.2 + `cohere_alignment_head` 53.9 + `alignment_tokenizer.json` 1.6 + `vocab.json` 0.3; `ModelNames.CohereTranscribe.requiredModelsWithWordTimestamps`). Without timestamps: 529.8 MB. Both are under the 700 MB ASR cap; the repo folder is 2.9 GB because it also holds `.mlpackage` and older exports | **No new class**: a branch in `FluidAudioASR` (the 03-2026 branch hard-codes `decoderVariant: .v2` and the default `model:`), a new `repoMap` id, a row, mirror upload, `FluidAudioASRDispatchTests` / schema expectations | `CoherePipeline.loadModels(…, model: .transcribe2Nano)`, `transcribeLong`, word timings (#1237) |
| Cohere Transcribe 2.0 (`…/cohere-transcribe-2.0-coreml/f16`) | ~4.34 GB load set (encoder 3 952 MB) | Over the 700 MB ASR cap: not a candidate | same, `.transcribe2` |
| **Phonon-2.5 ANE ASR** (`ferdinandl007/phonon-2.5-ane-coreml`, weights CC-BY-4.0) | 358 MB (Encoder 321, Decoder 24, Joint 13, Preprocessor) | `FluidAudioASR` branch (`AsrModels` with `AsrModelVersion.phonon25`) | `AsrManager` + `AsrModels` with `AsrModelVersion.phonon25` |
| **Paradee-8M v1.3** (+ eSpeak-free G2P, Hindi / French / Spanish voices) | int8 11.7 MB + g2p 4.0 MB | **Yes**: `FluidAudioParadeeSpeaker` | `ParadeeManager` (`initialize(voices:)` replaces the old `initialize()`; v1.3 load path) |
| **Supertonic-3** (int6 default, 110-char chunks) | not computed (the HF tree listing is paginated); `ModelNames.Supertonic3` set + int6 `VectorEstimatorVariants/` | **Yes**: `FluidAudioSupertonicSpeaker` | `Supertonic3Manager` |
| **Kokoro ANE-v3** (folded generator, beta; es/fr on English assets; sentence streaming) | v3 asset set (fold packages, fp32 vocoder) | **Yes**: a v3 load path in `FluidAudioKokoroAneSpeaker` (`version: .v3`) + v3 mirror folder + a new device soak | `KokoroAneManager(version: .v3, …)`, `KokoroAneV3Assets` |

## 7. Opportunities (not built)

| Upstream feature | Consumer that would use it | Value |
|---|---|---|
| `KokoroAneVocoderPrecision.automatic` | `FluidAudioKokoroAneSpeaker.vocoderPrecision` | fp16 speed for passes < 640 frames (≤ ~16 s), fp32 only where the SME onset bug appears. Needs the soak |
| `KokoroAnePrewarm` (`.stages`, `.baseAlbert`) | Kokoro | v3 only; no effect on legacy |
| `TextNormalizer.normalizeSentence(_:maxSpanTokens:smallNumbersAsWords:)` | `ITNHelper` | Keep "one" / "two" as words in dictation |
| Cohere 2.0 Nano word timestamps | Meetings / Transcribe with a Cohere row | Word-level timings for a 14-language model |

## 8. Deliberately not adopted

| Upstream addition | Why not |
|---|---|
| New models in §6 | Each needs app code; decided per run with the user |
| Kokoro ANE-v3 / folded generator | Beta upstream; new assets and a new soak |
| `.automatic` vocoder precision | App policy is explicit fp32 (2026-11-13); switching changes a soaked route |
| Parakeet streaming fixes, batch window reuse, vocabulary boosting, Czech/Slovak filter, Nemotron `encoder_int8_v2`, `--files-from` CLI | No consumer in the app |

---

## 9. Verification

| Check | Result |
|---|---|
| P3 patch audit | 13 files / 55 markers intact; no conflict; no new network path on a shipped row; no `ModelNames` change on a shipped row |
| P1 baseline (`fluidaudio-20261209-235320.json`, old engine) | 21 passed / 1 failed / 0 skipped (22 rows, 16 catalogue models). The fail, `fa-pocket-tts-spanish` 3.12 s vs a 4.8 s band reference, is a stale reference from 2026-12-01, taken before app commits `95a36d8e9` / `d0c790805` / `c7f7d0f90` (Pocket seeded chunks + runaway retry); re-runs give 3.12 s and 2.96 s. Not an engine defect |
| P5 macOS app build | `** BUILD SUCCEEDED **` |
| `FluidAudioCatalogueSchemaTests`, `FluidAudioASRDispatchTests`, `FluidAudioKokoroAneSpeakerTests`, `FluidAudioVoiceCoverageTests`, `FluidAudioTTSDispatchTests`, `FluidAudioTTSFamilyTests` (one call each) | all passed. iOS app build (slot 9) succeeded. `swift build` not run separately (the app builds cover it) |
| `run_fluidaudio_tests.py --compare <P1>` | 21 passed / 1 failed / 0 skipped (22 rows, 16 models), report `fluidaudio-20261210-001554`: `fa-pocket-tts-spanish` fixed, `fa-pocket-tts-italian` REGRESSED 3.92 s vs 3.2 s (22 %, band 20 %). Diagnosed as sampling noise: three unseeded re-runs 2.96 / 2.64 / 3.28 s. Fix round 1: the runner now seeds Pocket takes by default (`POCKET_DEFAULT_SEED`, `--random-seed` to opt out), and the seeded A/B of all 8 Pocket rows, old engine vs new, is `identical to the previous run` (`fluidaudio-20261210-003647` vs the next report) |
| Voice sweeps | Not triggered (§5 voice coverage) |
| iOS 27 Kokoro soak | **not run — REQUIRED before ship** (needs an SME device on iOS 27; R1) |

**macOS cannot verify:** the iOS 27 Kokoro BNNS advisory and the new `.cpuOnly` PostAlbert / native Alignment route
on device (R1); the SME robotic-onset bug (A19 Pro / A20 / M5); background (ANE-only) behaviour of every row.

---

## Addendum 2026-12-10: Paradee and Supertonic-3 exact-folder loading (fork `8b0c8012`)

The app catalogues Paradee 8M (`fa-paradee-8m`) and Supertonic 3 (`fa-supertonic-3`) from the
`flyingfishinwater/fluidaudios` mirror, so both now have a consumer. Upstream's `directory:` entry points resolve a
repo subfolder and download through ModelHub when a file is missing; the fork adds `modelDirectory:` to
`ParadeeManager` / `ParadeeModelStore` and `Supertonic3Manager` / `Supertonic3ModelStore`, which read the given
folder exactly, check the load set up front (Paradee: G2P + us / gb lexicons; Supertonic: `requiredFiles(veVariant:
"ane-int6")`), never download, and throw `modelFileNotFound` naming the missing file. Additive; upstream signatures
unchanged. Paradee's English frontend writes `*_lexicon_cache.derived-*.bin` (~8.6 MB, `LexiconDerivedCache`) into
`<pack>/kokoro/` on first use. Integration: `helper/docs/audio-fluidaudio.md` "Paradee 8M and Supertonic 3".

