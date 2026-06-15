# Real-Time Bilingual Acoustic Turn Predictor (O(1) Streaming)

An end-to-end, real-time voice activity and turn-taking detection engine optimized for low-latency speech-to-intent pipeline handoffs.

The system processes continuous streaming speech in 10 ms frames, extracts acoustic/prosodic signals, and uses a state-cached recurrent model to detect turn yields with sub-millisecond per-frame runtime.

## Highlights

- Real-time frame processing with low latency.
- Constant-time inference per frame through hidden-state caching.
- Turn-event filtering using a 3-frame hysteresis policy.
- Optimized for fast local execution (CPU/MPS).

## Performance Benchmarks

Measured on MacBook Pro with MPS acceleration.

| Metric | Value | Notes |
|---|---:|---|
| Per-frame latency | 0.337 ms | Production target: < 10.0 ms |
| Time complexity | O(1) | Constant per-frame runtime with persistent state |
| Frame-level sequence accuracy | 99.79% | Inflated by class imbalance |
| Turn-event precision | 0.7324 | Improved with 3-frame confirmation |
| Turn-event recall | 0.8000 | Improved using weighted positive class loss |
| Turn-shift F1 score | 0.7647 | Balanced precision/recall on turn changes |

## System Architecture

Traditional bidirectional sequence models often depend on full-history processing, which introduces O(T) behavior over time. This project instead uses a unidirectional, state-cached GRU to maintain constant-time incremental updates.

### Streaming pipeline

1. 10 ms audio frame chunk
2. Acoustic feature extraction (66-dim feature vector: pitch, energy, MFCC-style descriptors)
3. Acoustic turn predictor (state-cached GRU step using h(t-1))
4. Sigmoid scoring (frame-level turn probability)
5. 3-frame hysteresis filter (debounce spikes and micro-pauses)
6. Pipeline coordinator trigger (fires handoff, resets cache, forwards control downstream)

### Optimization details

1. Class imbalance mitigation

Conversational streams are heavily imbalanced (approximately 95% hold/silence vs. 5% turn transitions). Training uses BCEWithLogitsLoss with pos_weight = 10.0 to penalize missed transitions.

2. Hysteresis smoothing

The coordinator requires a confidence threshold > 0.45 for 3 consecutive frames (30 ms) before triggering a turn event, reducing false positives from transient noise.

## Repository Layout

```text
acoustic_turn_predictor/
├── src/
│   ├── dataset.py
│   ├── dsp.py
│   └── model.py
├── train.py
├── evaluate_metrics.py
├── pipeline_orchestrator.py
├── stream_inference.py
├── save_sample.py
├── test_dataset.py
├── test_dspy.py
├── requirements.txt
├── best_frame_turn_predictor.pt
├── best_turn_predictor.pt
└── turn_predictor_checkpoint.pt
```

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python3 train.py
```

### 3. Run evaluation metrics

```bash
python3 evaluate_metrics.py
```

### 4. Run streaming orchestration

```bash
python3 pipeline_orchestrator.py
```

## Notes

- If MPS is not available, the pipeline should fall back to CPU execution.
- Reported frame-level accuracy should be interpreted alongside event-level precision/recall/F1 due to class imbalance.