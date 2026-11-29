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
  sources: (relativeDir = '') =>
    req<{ count: number; items: MediaEntry[] }>(
      `/api/v1/sources?root_alias=input&relative_dir=${encodeURIComponent(relativeDir)}`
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
  images: (rootAlias: 'output' | 'input' = 'output') =>
    req<{ count: number; items: MediaEntry[] }>(`/api/v1/images?root_alias=${rootAlias}`),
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
  exportLabelStudio: (payload: Record<string, unknown>) =>
    req<{ count: number; label_studio_json: unknown[] }>('/api/v1/exports/label-studio', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};
