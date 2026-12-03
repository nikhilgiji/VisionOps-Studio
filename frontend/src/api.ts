export interface MediaEntry {
  root_alias: string;
  relative_path: string;
  name: string;
  size_bytes: number;
  mtime: number;
  extension: string;
}

export interface VideoMetadata {
  width: number | null;
  height: number | null;
  duration_seconds: number | null;
  avg_fps: number | null;
  codec: string | null;
  pixel_format: string | null;
  nb_frames: number | null;
  size_bytes: number;
}

export interface JobRecord {
  id: string;
  operation: string;
  status: string;
  config: Record<string, unknown>;
  result: {
    total_videos?: number;
    total_frames_extracted?: number;
    total_images_processed?: number;
    elapsed_seconds?: number;
    output_relative_dir?: string;
  } | null;
  error_message: string | null;
  progress_current: number;
  progress_total: number;
  attempt: number;
  created_at: string | null;
  started_at: string | null;
  completed_at: string | null;
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  ready: () => req<{ ready: boolean; ffmpeg_available: boolean; roots_mounted: boolean }>('/api/v1/health/ready'),
  devices: () => req<{ gpu_available: boolean; mode: string; note: string }>('/api/v1/devices'),
  sources: (relativeDir = '', rootAlias: 'input' | 'output' = 'input') =>
    req<{ count: number; items: MediaEntry[] }>(
      `/api/v1/sources?root_alias=${rootAlias}&relative_dir=${encodeURIComponent(relativeDir)}`
    ),
  uploadVideo: async (file: File) => {
    const res = await fetch(`/api/v1/videos/uploads?filename=${encodeURIComponent(file.name)}`, {
      method: 'POST',
      body: file,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Upload failed (${res.status})`);
    }
    return res.json() as Promise<{ root_alias: string; relative_path: string; size_bytes: number }>;
  },
  images: (rootAlias: 'output' | 'input' = 'output', relativeDir?: string) =>
    req<{ count: number; items: MediaEntry[] }>(
      `/api/v1/images?root_alias=${rootAlias}${relativeDir ? `&relative_dir=${encodeURIComponent(relativeDir)}` : ''}`
    ),
  probe: (relative_path: string) =>
    req<{ metadata: VideoMetadata }>('/api/v1/videos/probe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ root_alias: 'input', relative_path }),
    }),
  previewNames: (payload: {
    source_stem: string;
    count: number;
    naming: { prefix: string; suffix: string; zero_pad: number; start_index: number; include_source_stem: boolean; image_format: string };
  }) =>
    req<{ samples: string[] }>('/api/v1/preview/names', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  submitJob: (payload: Record<string, unknown>) =>
    req<{ created: boolean; job: JobRecord }>('/api/v1/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Idempotency-Key': crypto.randomUUID() },
      body: JSON.stringify(payload),
    }),
  jobs: () => req<{ items: JobRecord[] }>('/api/v1/jobs'),
  cancelJob: (id: string) => req<{ job: JobRecord }>(`/api/v1/jobs/${id}/cancel`, { method: 'POST' }),
  retryJob: (id: string) => req<{ job: JobRecord }>(`/api/v1/jobs/${id}/retry`, { method: 'POST' }),
  jobArtifacts: (id: string) => req<{ job_id: string; images: string[]; manifests: string[] }>(`/api/v1/jobs/${id}/artifacts`),
  models: () =>
    req<{
      models: {
        model_id: string;
        display_name: string;
        supported_modes: string[];
        available: boolean;
        unavailable_reason: string | null;
      }[];
    }>('/api/v1/models'),
  datasetSplit: (payload: Record<string, unknown>) =>
    req<{ counts: { train: number; val: number; test: number }; group_count: number | null }>('/api/v1/datasets/split', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  datasetQC: (payload: Record<string, unknown>) =>
    req<{
      summary: { total_images: number; ok_count: number; flagged_count: number; corrupt_count: number; duplicate_count: number; blurry_count: number };
      findings: { relative_path: string; status: string; reasons: string[]; sharpness: number | null }[];
    }>('/api/v1/datasets/qc', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  previewRename: (payload: Record<string, unknown>) =>
    req<{
      plan_id: string;
      has_collisions: boolean;
      operations: { source_relative: string; target_relative: string; collision: boolean; reason: string | null }[];
    }>('/api/v1/files/rename/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  executeRename: (payload: Record<string, unknown>) =>
    req<{ plan_id: string; renamed: number; skipped: number }>('/api/v1/files/rename/execute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  runPipeline: (payload: Record<string, unknown>) =>
    req<{
      pipeline_name: string;
      total_elapsed_seconds: number;
      stages: { stage_index: number; operation: string; status: string; elapsed_seconds: number; frames_extracted?: number; images_processed?: number }[];
    }>('/api/v1/pipelines/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  presets: (operation?: string) =>
    req<{
      items: { id: string; name: string; operation: string; config: Record<string, unknown>; is_builtin: boolean }[];
    }>(operation ? `/api/v1/presets?operation=${operation}` : '/api/v1/presets'),
  createPreset: (payload: { name: string; operation: string; config: Record<string, unknown> }) =>
    req<{ preset: { id: string; name: string } }>('/api/v1/presets', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  conversionCapabilities: () =>
    req<{
      capabilities: {
        torch_available: boolean;
        onnx_available: boolean;
        onnxruntime_available: boolean;
        tensorrt_available: boolean;
        cuda_available: boolean;
      };
    }>('/api/v1/conversion/capabilities'),
  convertModel: (payload: Record<string, unknown>) =>
    req<{ source_model: string; target_format: string; output_path: string; size_mb: number; onnxruntime_verified: boolean }>(
      '/api/v1/conversion/convert',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  exportLabelStudio: (payload: Record<string, unknown>) =>
    req<{ count: number; label_studio_json: unknown[] }>('/api/v1/exports/label-studio', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  runSam2Predict: (payload: Record<string, unknown>) =>
    req<{
      model_id: string;
      images_processed: number;
      output_dir?: string;
      output_file: string;
      overlay_relative_paths?: string[];
      overlay_video_file?: string | null;
      overlay_video_relative_path?: string | null;
      frames_saved?: boolean;
      label_studio_json: unknown[];
    }>(
      '/api/v1/segmentation/predict',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),
  extractHardFrame: (payload: Record<string, unknown>) =>
    req<{ output_folder: string; record: { output_filename: string; timestamp_seconds: number; failure_reason: string } }>(
      '/api/v1/videos/extract-hard-frame',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),
  datasetDoctor: (payload: Record<string, unknown>) =>
    req<{
      diagnostics_count: number;
      diagnostics: { code: string; severity: string; count: number; remediation: string }[];
      analytics: { total_images: number; resolution_distribution: Record<string, number> };
    }>('/api/v1/datasets/doctor', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  searchSimilar: (payload: Record<string, unknown>) =>
    req<{
      index_stats: { total_indexed: number; computed: number; reused: number };
      matches: { relative_path: string; score: number }[];
    }>('/api/v1/search/similar', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  sqlExport: (payload: Record<string, unknown>) =>
    req<{ target: string; written: Record<string, number> }>('/api/v1/sql/export-manifest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  tileImage: (payload: Record<string, unknown>) =>
    req<{ tile_count: number; orig_width: number; orig_height: number }>('/api/v1/images/tile', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  augmentImage: (payload: Record<string, unknown>) =>
    req<{ count: number; seed: number }>('/api/v1/images/augment', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  pickFolder: (title?: string) =>
    req<{ path: string; cancelled: boolean }>('/api/v1/system/pick-folder', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: title || 'Select Folder' }),
    }),
  pickFile: (title?: string) =>
    req<{ path: string; cancelled: boolean }>('/api/v1/system/pick-file', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: title || 'Select Image File' }),
    }),
  depthModels: () =>
    req<{ models: { model_id: string; display_name: string; depth_type: string; available: boolean; unavailable_reason: string | null }[] }>('/api/v1/depth/models'),
  runDepthPredict: (payload: Record<string, unknown>) =>
    req<{
      images_processed: number;
      output_dir: string;
      preview_relative_paths: string[];
      overlay_video_file?: string | null;
      overlay_video_relative_path?: string | null;
      frames_saved?: boolean;
      manifest_file: string;
    }>('/api/v1/depth/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  detectionModels: () =>
    req<{ models: { model_id: string; display_name: string; supported_modes: string[]; available: boolean; unavailable_reason: string | null }[] }>('/api/v1/detection/models'),
  runDetectionPredict: (payload: Record<string, unknown>) =>
    req<{
      model_id: string;
      images_processed: number;
      total_boxes: number;
      output_dir: string;
      output_file: string;
      preview_relative_paths: string[];
      overlay_video_file?: string | null;
      overlay_video_relative_path?: string | null;
      frames_saved?: boolean;
    }>('/api/v1/detection/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  exportBoxes: (payload: Record<string, unknown>) =>
    req<{ format: string; data: unknown }>('/api/v1/exports/boxes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  evaluateTide: (payload: Record<string, unknown>) =>
    req<{ precision: number; recall: number; counts: Record<string, number> }>('/api/v1/evaluation/tide', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  autoOptimizeTide: (payload: Record<string, unknown>) =>
    req<{
      baseline_metrics: { precision: number; recall: number; f1: number; counts: Record<string, number> };
      best_metrics: { precision: number; recall: number; f1: number; counts: Record<string, number> };
      f1_gain: number;
      best_config: { box_threshold: number; max_boxes: number; text_prompt: string; prompt_suggestions: string[] };
      iterations_run: number;
      history: {
        iteration: number;
        box_threshold: number;
        max_boxes: number;
        precision: number;
        recall: number;
        f1: number;
        dominant_error: string;
        action: string;
        kept: boolean;
      }[];
      saved_preset: { id: string; name: string } | null;
    }>('/api/v1/evaluation/auto-optimize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  mcpManifest: () =>
    req<{
      protocol: string;
      server_name: string;
      transport: string;
      tools: { name: string; description: string; requires_approval: boolean }[];
      resources: { uri: string; description: string }[];
    }>('/api/v1/mcp/manifest'),
  agentPlan: (payload: Record<string, unknown>) =>
    req<{
      id: string;
      plan_hash: string;
      provider: string;
      model: string;
      status: string;
      requires_approval: boolean;
      steps: { tool: string; requires_approval: boolean; arguments: Record<string, unknown> }[];
    }>('/api/v1/agent/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  agentExecute: (plan_id: string, approve: boolean) =>
    req<{ executed: boolean; dispatched: { tool: string; status: string; job_id?: string; count?: number; reason?: string; note?: string }[] }>(
      '/api/v1/agent/execute',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ plan_id, approve }),
      }
    ),
  agentTestConnection: (payload: Record<string, unknown>) =>
    req<{ connected: boolean; provider: string; model: string; message: string; available_models?: string[] }>(
      '/api/v1/agent/test-connection',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),
  runEvalArena: () =>
    req<{ total_tasks: number; passed: number; pass_rate: number; unauthorized_operations_executed: number }>(
      '/api/v1/advisors/eval-arena',
      { method: 'POST' }
    ),
  recommendModel: (objective: string, vram_gb: number) =>
    req<{ recommended: { model_id: string; est_vram_gb: number; modes: string[] }; note: string }>(
      '/api/v1/advisors/model-recommend',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ objective, vram_gb }),
      }
    ),
  prioritizeActiveLearning: (predictions: { image: string; score: number }[], top_k = 5) =>
    req<{ queue_size: number; review_queue: { image: string; score: number; uncertainty: number }[] }>(
      '/api/v1/active-learning/prioritize',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ predictions, top_k }),
      }
    ),
  inferenceModels: () =>
    req<{
      models: { name: string; size_bytes: number; size_mb: number; format: string }[];
      configs?: { name: string; size_bytes: number; format: string }[];
      supported_extensions?: string[];
      supported_config_extensions?: string[];
    }>('/api/v1/inference/models'),
  uploadInferenceModel: async (file: File) => {
    const res = await fetch(`/api/v1/inference/models/upload?filename=${encodeURIComponent(file.name)}`, {
      method: 'POST',
      body: file,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Model upload failed (${res.status})`);
    }
    return res.json() as Promise<{ name: string; size_bytes: number; size_mb: number; format: string }>;
  },
  uploadInferenceConfig: async (file: File) => {
    const res = await fetch(`/api/v1/inference/configs/upload?filename=${encodeURIComponent(file.name)}`, {
      method: 'POST',
      body: file,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Config upload failed (${res.status})`);
    }
    return res.json() as Promise<{ name: string; size_bytes: number; format: string }>;
  },
  inferenceRuns: () =>
    req<{
      runs: {
        run_id: string;
        run_name?: string;
        model_name: string;
        model_task?: string;
        runtime_backend?: string;
        runtime_note?: string | null;
        video_relative_path: string;
        annotated_video_relative_path?: string | null;
        class_counts?: Record<string, number>;
        created_at_utc: string;
        params: Record<string, unknown>;
        metrics: {
          frames_evaluated: number;
          total_detections: number;
          mean_latency_ms: number;
          p95_latency_ms: number;
          mean_fps: number;
          mean_confidence: number;
        };
        series: {
          frame_index: number;
          filename: string;
          latency_ms: number;
          fps: number;
          detections: number;
          avg_confidence: number;
        }[];
      }[];
    }>('/api/v1/inference/runs'),
  runInference: (payload: {
    video_relative_path?: string;
    video_folder_relative_path?: string;
    model_name: string;
    config_name?: string | null;
    output_relative_dir?: string;
    run_name?: string;
    model_task?: string;
    prompt?: string;
    every_nth?: number;
    conf_threshold?: number;
    max_frames?: number;
    input_width?: number | null;
    input_height?: number | null;
    auto_resize?: boolean;
    resize_mode?: 'letterbox' | 'stretch';
    save_frames?: boolean;
  }) =>
    req<{
      run: {
        run_id: string;
        run_name?: string;
        model_name: string;
        model_task?: string;
        runtime_backend?: string;
        runtime_note?: string | null;
        video_relative_path: string;
        annotated_video_relative_path?: string | null;
        class_counts?: Record<string, number>;
        created_at_utc: string;
        params: Record<string, unknown>;
        metrics: {
          frames_evaluated: number;
          total_detections: number;
          mean_latency_ms: number;
          p95_latency_ms: number;
          mean_fps: number;
          mean_confidence: number;
        };
        series: {
          frame_index: number;
          filename: string;
          latency_ms: number;
          fps: number;
          detections: number;
          avg_confidence: number;
        }[];
      };
    }>('/api/v1/inference/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  integrationsS3List: (payload: Record<string, unknown>) =>
    req<{ bucket: string; count: number; objects: { key: string; size_bytes: number; last_modified?: string }[] }>(
      '/api/v1/integrations/s3/list',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  integrationsS3Download: (payload: Record<string, unknown>) =>
    req<{ downloaded: boolean; key: string; target_root: string; target_relative_path: string }>(
      '/api/v1/integrations/s3/download',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  integrationsS3Upload: (payload: Record<string, unknown>) =>
    req<{ uploaded: boolean; bucket: string; key: string }>(
      '/api/v1/integrations/s3/upload',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  integrationsLabelStudioPush: (payload: Record<string, unknown>) =>
    req<{ pushed_tasks: number; project_id: number; endpoint: string }>(
      '/api/v1/integrations/label-studio/push',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  integrationsMlflowPush: (payload: Record<string, unknown>) =>
    req<{ mlflow_run_id: string; experiment_id: string; experiment_name: string; params_logged: number; metrics_logged: number }>(
      '/api/v1/integrations/mlflow/push',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
};
