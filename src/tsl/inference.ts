import * as ort from 'onnxruntime-web/wasm';
import { TSL_IN_DIM, TSL_SEQ_LEN } from './preprocess';
import type {
  TslInferenceConfig,
  TslInferenceResult,
  TslLabelsFile,
  TslPredictionItem,
} from './types';

// Use the bundled WASM-only ORT build so JS glue is bundled by Vite (no dynamic .mjs import from public/).
// Only the .wasm binary is fetched locally from public/ort/ with single-threaded execution (no COOP/COEP needed).
ort.env.wasm.wasmPaths = {
  wasm: '/ort/ort-wasm-simd-threaded.wasm',
};
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

const MODEL_URL = '/models/tsl/tsl_model.onnx';

const LABELS_URL = '/models/tsl/labels.json';
const CONFIG_URL = '/models/tsl/inference_config.json';

function softmax(logits: Float32Array): Float32Array {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  const invSum = sum > 0 ? 1 / sum : 1 / logits.length;
  for (let i = 0; i < logits.length; i++) {
    exps[i] *= invSum;
  }
  return exps;
}

export class TslOnnxEngine {
  private session: ort.InferenceSession | null = null;
  private labels: TslLabelsFile | null = null;
  private config: TslInferenceConfig | null = null;

  async loadMetadata(): Promise<{ labels: TslLabelsFile; config: TslInferenceConfig }> {
    if (this.labels && this.config) {
      return { labels: this.labels, config: this.config };
    }
    const [labelsRes, cfgRes] = await Promise.all([
      fetch(LABELS_URL, { cache: 'no-store' }),
      fetch(CONFIG_URL, { cache: 'no-store' }),
    ]);
    if (!labelsRes.ok) {
      throw new Error(`Failed to load ${LABELS_URL} (${labelsRes.status})`);
    }
    if (!cfgRes.ok) {
      throw new Error(`Failed to load ${CONFIG_URL} (${cfgRes.status})`);
    }
    this.labels = (await labelsRes.json()) as TslLabelsFile;
    this.config = (await cfgRes.json()) as TslInferenceConfig;
    return { labels: this.labels, config: this.config };
  }

  getModelVersionTag(): string {
    const config = this.config;
    const labels = this.labels;
    const recipe = config?.aug_recipe || config?.primary_source_experiment || 'default';
    const numClasses = config?.num_classes ?? labels?.num_classes ?? 0;
    const featDim = config?.feature_dim ?? config?.in_dim ?? TSL_IN_DIM;
    const ensTag = config?.ensemble_seeds?.length
      ? `ens${config.ensemble_seeds.length}`
      : 'single';
    return `${recipe}_${numClasses}_${featDim}_${ensTag}`;
  }

  getModelSummary(): string {
    const config = this.config;
    const labels = this.labels;
    if (!config) return 'loading...';
    const recipe = config.aug_recipe || config.primary_source_experiment || 'tsl';
    const numClasses = config.num_classes ?? labels?.num_classes ?? 0;
    const featDim = config.feature_dim ?? config.in_dim ?? TSL_IN_DIM;
    const ensTag = config.ensemble_seeds?.length
      ? `ens${config.ensemble_seeds.length}`
      : 'single';
    return `${recipe} (${numClasses}c, ${featDim}d, ${ensTag})`;
  }

  async ensureModelLoaded(): Promise<void> {
    await this.loadMetadata();
    if (this.session) return;

    const versionedModelUrl = `${MODEL_URL}?v=${encodeURIComponent(this.getModelVersionTag())}`;
    const modelRes = await fetch(versionedModelUrl, { cache: 'no-store' });
    if (!modelRes.ok) {
      throw new Error(`Failed to load ${versionedModelUrl} (${modelRes.status})`);
    }
    const modelBytes = new Uint8Array(await modelRes.arrayBuffer());

    this.session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
  }

  getLabels(): TslLabelsFile | null {
    return this.labels;
  }

  getConfig(): TslInferenceConfig | null {
    return this.config;
  }

  async predict(
    tensorData: Float32Array,
    mergeVariants = true
  ): Promise<TslInferenceResult> {
    await this.ensureModelLoaded();
    const session = this.session;
    const labels = this.labels;
    const config = this.config;
    if (!session || !labels || !config) {
      throw new Error('TSL ONNX engine is not initialized.');
    }

    const inputName = config.input_name || 'landmarks';
    const outputName = config.output_name || 'logits';
    const seqLen = config.seq_len || TSL_SEQ_LEN;
    const inDim = config.feature_dim ?? config.in_dim ?? TSL_IN_DIM;
    if (tensorData.length !== seqLen * inDim) {
      throw new Error(
        `TSL input tensor length mismatch: got ${tensorData.length}, expected ${seqLen * inDim} ([1, ${seqLen}, ${inDim}]).`
      );
    }
    const inputTensor = new ort.Tensor('float32', tensorData, [1, seqLen, inDim]);

    const t0 = performance.now();
    const outputs = await session.run({ [inputName]: inputTensor });
    const latencyMs = performance.now() - t0;

    const rawLogits = outputs[outputName]?.data as Float32Array | undefined;
    if (!rawLogits || rawLogits.length !== labels.num_classes) {
      throw new Error(`Unexpected ONNX output shape for "${outputName}".`);
    }

    const probs = softmax(rawLogits);
    const nullIdx = labels.class_to_index['null_act'] ?? 0;
    const pNull = probs[nullIdx] ?? 0;
    const baseWordMap = labels.class_to_base_word;

    let ranked: TslPredictionItem[];
    if (mergeVariants && baseWordMap) {
      // Sum softmax probs across classes sharing the same class_to_base_word;
      // keep null_act strictly separate and track raw winning classId per group.
      const groups = new Map<
        string,
        {
          totalProb: number;
          bestRawProb: number;
          bestIndex: number;
          bestClassId: string;
          displayTh: string;
          baseWord: string;
        }
      >();
      for (let i = 0; i < probs.length; i++) {
        const classId = labels.classes[i];
        const prob = probs[i];
        const displayTh = labels.class_to_display_th[classId] ?? classId;
        const groupKey =
          classId === 'null_act'
            ? '__null_act__'
            : (baseWordMap[classId] ?? displayTh);
        const existing = groups.get(groupKey);
        if (!existing) {
          groups.set(groupKey, {
            totalProb: prob,
            bestRawProb: prob,
            bestIndex: i,
            bestClassId: classId,
            displayTh,
            baseWord: classId === 'null_act' ? 'null_act' : groupKey,
          });
        } else {
          existing.totalProb += prob;
          if (prob > existing.bestRawProb) {
            existing.bestRawProb = prob;
            existing.bestIndex = i;
            existing.bestClassId = classId;
          }
        }
      }
      ranked = Array.from(groups.values()).map((g) => ({
        index: g.bestIndex,
        classId: g.bestClassId,
        displayTh: g.displayTh,
        baseWord: g.baseWord,
        prob: g.totalProb,
      }));
    } else {
      ranked = [];
      for (let i = 0; i < probs.length; i++) {
        const classId = labels.classes[i];
        const displayTh = labels.class_to_display_th[classId] ?? classId;
        ranked.push({
          index: i,
          classId,
          displayTh,
          baseWord:
            classId === 'null_act'
              ? 'null_act'
              : (baseWordMap?.[classId] ?? displayTh),
          prob: probs[i],
        });
      }
    }

    ranked.sort((a, b) => b.prob - a.prob);

    const top1 = ranked[0];
    const top2 = ranked[1];
    const margin = top1.prob - (top2?.prob ?? 0);

    return {
      top3: ranked.slice(0, 3),
      top1,
      pNull,
      margin,
      latencyMs,
    };
  }

  async dispose(): Promise<void> {
    if (this.session) {
      try {
        await this.session.release();
      } catch {
        // Ignore release errors during cleanup
      }
      this.session = null;
    }
  }
}
