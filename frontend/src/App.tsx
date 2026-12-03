import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Bookmark,
  Check,
  CheckCircle2,
  ChevronRight,
  Code2,
  Cpu,
  Database,
  Download,
  Film,
  FolderOpen,
  GitBranch,
  HardDrive,
  Image as ImageIcon,
  Layers,
  LayoutDashboard,
  Play,
  RefreshCw,
  RotateCcw,
  Scan,
  ShieldCheck,
  Sparkles,
  Wrench,
  XCircle,
} from 'lucide-react';
import { api, JobRecord, MediaEntry, VideoMetadata } from './api';

type Tab = 'dashboard' | 'extract' | 'image' | 'dataset' | 'pipelines' | 'segmentation' | 'auto_depth' | 'auto_detect' | 'live_inference' | 'tide_eval' | 'conversion' | 'copilot' | 'integrations' | 'jobs';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function FolderPickerInput({
  value,
  onChange,
  placeholder,
  title = 'Select Folder',
}: {
  value: string;
  onChange: (val: string) => void;
  placeholder?: string;
  title?: string;
}) {
  const [picking, setPicking] = useState(false);
  return (
    <div className="flex gap-1.5">
      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800"
      />
      <button
        type="button"
        disabled={picking}
        onClick={async () => {
          setPicking(true);
          try {
            const res = await api.pickFolder(title);
            if (!res.cancelled && res.path) onChange(res.path);
          } catch {
            // ignore picker errors
          } finally {
            setPicking(false);
          }
        }}
        title={title}
        className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
      >
        <FolderOpen className="h-3.5 w-3.5" />
        {picking ? '...' : 'Browse'}
      </button>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const styles: Record<string, string> = {
    completed: 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-600/20',
    running: 'bg-indigo-50 text-indigo-700 ring-1 ring-indigo-600/20',
    queued: 'bg-amber-50 text-amber-700 ring-1 ring-amber-600/20',
    failed: 'bg-rose-50 text-rose-700 ring-1 ring-rose-600/20',
    cancelled: 'bg-slate-100 text-slate-600 ring-1 ring-slate-500/20',
    interrupted: 'bg-orange-50 text-orange-700 ring-1 ring-orange-600/20',
  };
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${styles[status] || styles.cancelled}`}>
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          status === 'completed' ? 'bg-emerald-500' : status === 'running' ? 'bg-indigo-500 animate-pulse' : status === 'failed' ? 'bg-rose-500' : 'bg-slate-400'
        }`}
      />
      {status}
    </span>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>('dashboard');
  const [ready, setReady] = useState<boolean | null>(null);
  const [deviceNote, setDeviceNote] = useState<string>('Checking compute devices...');
  const [sources, setSources] = useState<MediaEntry[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [probed, setProbed] = useState<{ path: string; meta: VideoMetadata } | null>(null);

  // Video Studio
  const [videoSubTab, setVideoSubTab] = useState<'extract' | 'compare'>('extract');
  const [sourceSubdir, setSourceSubdir] = useState<string>('');
  const [previewVideoIdx, setPreviewVideoIdx] = useState<number>(0);
  const [uploadingVideo, setUploadingVideo] = useState(false);
  const [mode, setMode] = useState<'every_nth' | 'fps'>('every_nth');
  const [everyNth, setEveryNth] = useState<number>(10);
  const [targetFps, setTargetFps] = useState<number>(2);
  const [outputDir, setOutputDir] = useState<string>('dataset_run_01');
  const [prefix, setPrefix] = useState<string>('frame');
  const [zeroPad, setZeroPad] = useState<number>(5);
  const [imageFormat, setImageFormat] = useState<'jpg' | 'png' | 'webp'>('jpg');
  const [namePreview, setNamePreview] = useState<string[]>([]);
  const [copiedSdk, setCopiedSdk] = useState(false);

  // Side-by-Side Compare & Hard-Frame Extractor (VO-048)
  const rawVideoRef = useRef<HTMLVideoElement | null>(null);
  const predVideoRef = useRef<HTMLVideoElement | null>(null);
  const [cmpRawFolder, setCmpRawFolder] = useState<string>('');
  const [cmpPredFolder, setCmpPredFolder] = useState<string>('');
  const [cmpMatchedPairs, setCmpMatchedPairs] = useState<{ name: string; raw: string; pred: string }[]>([]);
  const [cmpRawVideo, setCmpRawVideo] = useState<string>('');
  const [cmpPredVideo, setCmpPredVideo] = useState<string>('');
  const [cmpPredRoot, setCmpPredRoot] = useState<'input' | 'output'>('output');
  const [outputVideos, setOutputVideos] = useState<MediaEntry[]>([]);
  const [cmpPrefix, setCmpPrefix] = useState<string>('hard');
  const [cmpFolder, setCmpFolder] = useState<string>('hard_frames_raw');
  const [cmpPredOutFolder, setCmpPredOutFolder] = useState<string>('hard_frames_seg');
  const [cmpFormat, setCmpFormat] = useState<'jpg' | 'png' | 'webp'>('jpg');
  const [cmpReason, setCmpReason] = useState<string>('missed_object');
  const [cmpExtracted, setCmpExtracted] = useState<{ output_filename: string; timestamp_seconds: number; failure_reason: string }[]>([]);

  // Presets
  const [presets, setPresets] = useState<{ id: string; name: string; operation: string; config: Record<string, unknown>; is_builtin: boolean }[]>([]);

  // Live Video Inference & MLflow-Style Metrics Studio (VO-049)
  type InferenceRun = {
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
  const [infModels, setInfModels] = useState<{ name: string; size_bytes: number; size_mb: number; format: string }[]>([]);
  const [infConfigs, setInfConfigs] = useState<{ name: string; size_bytes: number; format: string }[]>([]);
  const [infSelectedConfig, setInfSelectedConfig] = useState<string>('');
  const [infUploadingConfig, setInfUploadingConfig] = useState<boolean>(false);
  const [infRuns, setInfRuns] = useState<InferenceRun[]>([]);
  const [infActiveRun, setInfActiveRun] = useState<InferenceRun | null>(null);
  const [infSelectedModel, setInfSelectedModel] = useState<string>('builtin_telemetry_probe');
  const [infModelTask, setInfModelTask] = useState<string>('detection');
  const [infPrompt, setInfPrompt] = useState<string>('');
  const [infSelectedVideo, setInfSelectedVideo] = useState<string>('');
  const [infVideoFolder, setInfVideoFolder] = useState<string>('');
  const [infInputMode, setInfInputMode] = useState<'single' | 'folder'>('single');
  const [infRunName, setInfRunName] = useState<string>('eval-run-01');
  const [infOutputDir, setInfOutputDir] = useState<string>('inference_runs');
  const [infEveryNth, setInfEveryNth] = useState<number>(5);
  const [infConfThreshold, setInfConfThreshold] = useState<number>(0.25);
  const [infMaxFrames, setInfMaxFrames] = useState<number>(60);
  const [infInputWidth, setInfInputWidth] = useState<string>('');
  const [infInputHeight, setInfInputHeight] = useState<string>('');
  const [infAutoResize, setInfAutoResize] = useState<boolean>(true);
  const [infResizeMode, setInfResizeMode] = useState<'letterbox' | 'stretch'>('letterbox');
  const [infUploadingModel, setInfUploadingModel] = useState<boolean>(false);
  const [infRunning, setInfRunning] = useState<boolean>(false);

  // Image Studio
  const [imgRoot, setImgRoot] = useState<'output' | 'input'>('output');
  const [imageEntries, setImageEntries] = useState<MediaEntry[]>([]);
  const [selectedImages, setSelectedImages] = useState<string[]>([]);
  const [imgResizeMode, setImgResizeMode] = useState<'none' | 'exact' | 'fit' | 'letterbox'>('letterbox');
  const [imgWidth, setImgWidth] = useState<number>(640);
  const [imgHeight, setImgHeight] = useState<number>(640);
  const [imgRotate, setImgRotate] = useState<0 | 90 | 180 | 270>(0);
  const [imgFlipH, setImgFlipH] = useState<boolean>(false);
  const [imgFlipV, setImgFlipV] = useState<boolean>(false);
  const [imgColor, setImgColor] = useState<'keep' | 'rgb' | 'grayscale'>('keep');
  const [imgFormat, setImgFormat] = useState<'jpg' | 'png' | 'webp'>('jpg');
  const [imgOutputDir, setImgOutputDir] = useState<string>('image_studio_run_01');

  // Dataset & QC (all user-configurable)
  const [dsSubdir, setDsSubdir] = useState<string>('');
  const [splitOutDir, setSplitOutDir] = useState<string>('dataset_split_01');
  const [splitTrain, setSplitTrain] = useState<number>(0.7);
  const [splitVal, setSplitVal] = useState<number>(0.2);
  const [splitTest, setSplitTest] = useState<number>(0.1);
  const [splitSeed, setSplitSeed] = useState<number>(42);
  const [splitGroupBySource, setSplitGroupBySource] = useState<boolean>(false);
  const [qcBlurThreshold, setQcBlurThreshold] = useState<number>(15.0);
  const [qcReportDir, setQcReportDir] = useState<string>('qc_report_latest');
  const [splitResult, setSplitResult] = useState<{ counts: { train: number; val: number; test: number }; group_count: number | null } | null>(null);
  const [qcResult, setQcResult] = useState<{
    summary: { total_images: number; ok_count: number; flagged_count: number; corrupt_count: number; duplicate_count: number; blurry_count: number };
  } | null>(null);

  // Pipelines & File Manager (all user-configurable)
  const [pipeInputMode, setPipeInputMode] = useState<'single' | 'folder'>('single');
  const [pipeVideoPath, setPipeVideoPath] = useState<string>('');
  const [pipeFolderPath, setPipeFolderPath] = useState<string>('');
  const [pipeOutDir, setPipeOutDir] = useState<string>('pipeline_run_01');
  const [pipeEveryNth, setPipeEveryNth] = useState<number>(10);
  const [pipeEnableTransform, setPipeEnableTransform] = useState<boolean>(true);
  const [pipeResizeMode, setPipeResizeMode] = useState<'letterbox' | 'fit' | 'exact'>('letterbox');
  const [pipeWidth, setPipeWidth] = useState<number>(640);
  const [pipeHeight, setPipeHeight] = useState<number>(640);
  const [pipeEnableQC, setPipeEnableQC] = useState<boolean>(true);
  const [pipeBlurThreshold, setPipeBlurThreshold] = useState<number>(15.0);
  const [pipeEnableSplit, setPipeEnableSplit] = useState<boolean>(true);
  const [pipeTrain, setPipeTrain] = useState<number>(0.7);
  const [pipeVal, setPipeVal] = useState<number>(0.2);
  const [pipeTest, setPipeTest] = useState<number>(0.1);
  const [pipeRunning, setPipeRunning] = useState(false);
  const [pipeResult, setPipeResult] = useState<{
    pipeline_name: string;
    total_elapsed_seconds: number;
    stages: { stage_index: number; operation: string; status: string; elapsed_seconds: number }[];
  } | null>(null);
  const [renamePrefix, setRenamePrefix] = useState<string>('clean_');
  const [renamePlan, setRenamePlan] = useState<{
    plan_id: string;
    has_collisions: boolean;
    operations: { source_relative: string; target_relative: string; collision: boolean; reason: string | null }[];
  } | null>(null);
  const [renameDone, setRenameDone] = useState<string | null>(null);

  // AI & Conversion
  const [models, setModels] = useState<{ model_id: string; display_name: string; supported_modes: string[]; available: boolean; unavailable_reason: string | null }[]>([]);
  const [samLabel, setSamLabel] = useState<string>('Object');
  const [samModelChoice, setSamModelChoice] = useState<string>('sam2-hiera-large');
  const [samVideoPath, setSamVideoPath] = useState<string>('');
  const [samVideoEveryNth, setSamVideoEveryNth] = useState<number>(30);
  const [samExtractingVideo, setSamExtractingVideo] = useState<boolean>(false);
  const [samOverlays, setSamOverlays] = useState<string[]>([]);
  const [samStatus, setSamStatus] = useState<string | null>(null);

  // Integrations Hub (MinIO/S3, Label Studio, MLflow, SQL)
  const [s3Endpoint, setS3Endpoint] = useState<string>('http://localhost:9000');
  const [s3Bucket, setS3Bucket] = useState<string>('visionops');
  const [s3AccessKey, setS3AccessKey] = useState<string>('minioadmin');
  const [s3SecretKey, setS3SecretKey] = useState<string>('minioadmin');
  const [s3Prefix, setS3Prefix] = useState<string>('');
  const [s3Objects, setS3Objects] = useState<{ key: string; size_bytes: number }[]>([]);
  const [s3UploadPath, setS3UploadPath] = useState<string>('');
  const [lsUrl, setLsUrl] = useState<string>('http://localhost:8080');
  const [lsToken, setLsToken] = useState<string>('');
  const [lsProjectId, setLsProjectId] = useState<number>(1);
  const [lsPredFile, setLsPredFile] = useState<string>('sam2_polygons/label_studio_predictions.json');
  const [mlfUri, setMlfUri] = useState<string>('http://localhost:5000');
  const [mlfExp, setMlfExp] = useState<string>('VisionOps-Studio');
  const [mlfRunId, setMlfRunId] = useState<string>('');
  const [intSqlUrl, setIntSqlUrl] = useState<string>('');
  const [intSqlRun, setIntSqlRun] = useState<string>('workspace_sync_01');
  const [intStatus, setIntStatus] = useState<string | null>(null);
  const [samMaxPolygons, setSamMaxPolygons] = useState<number>(20);
  const [samMaxPoints, setSamMaxPoints] = useState<number>(24);
  const [samOutDir, setSamOutDir] = useState<string>('sam2_polygons');
  const [samSaveFrames, setSamSaveFrames] = useState<boolean>(false);
  const [samVideoRel, setSamVideoRel] = useState<string | null>(null);
  const [depthSaveFrames, setDepthSaveFrames] = useState<boolean>(false);
  const [depthVideoRel, setDepthVideoRel] = useState<string | null>(null);
  const [detSaveFrames, setDetSaveFrames] = useState<boolean>(false);
  const [detVideoRel, setDetVideoRel] = useState<string | null>(null);
  const [infSaveFrames, setInfSaveFrames] = useState<boolean>(false);
  const [imgSourceLabel, setImgSourceLabel] = useState<string>('');
  const [samRunning, setSamRunning] = useState<boolean>(false);
  const [lsExportPreview, setLsExportPreview] = useState<string | null>(null);
  const [convCaps, setConvCaps] = useState<Record<string, boolean> | null>(null);
  const [convModel, setConvModel] = useState<string>('yolo11n-seg.pt');
  const [convFormat, setConvFormat] = useState<'onnx' | 'jit' | 'torchscript' | 'coreml'>('onnx');
  const [convPrecision, setConvPrecision] = useState<'fp32' | 'fp16' | 'int8'>('fp32');
  const [convImgsz, setConvImgsz] = useState<number>(640);
  const [convOpset, setConvOpset] = useState<number>(17);
  const [convOutDir, setConvOutDir] = useState<string>('converted_models');
  const [convRunning, setConvRunning] = useState<boolean>(false);
  const [convResult, setConvResult] = useState<{ output_path: string; size_mb: number; onnxruntime_verified: boolean; target_format: string } | null>(null);

  // V2 UI State: Doctor, Search, SQL Export, Depth, Detection, TIDE, Tiling/Augment
  const [doctorResult, setDoctorResult] = useState<{
    diagnostics_count: number;
    diagnostics: { code: string; severity: string; count: number; remediation: string }[];
    analytics: { total_images: number; resolution_distribution: Record<string, number> };
  } | null>(null);
  const [searchMatches, setSearchMatches] = useState<{ relative_path: string; score: number }[]>([]);
  const [sqlExportMsg, setSqlExportMsg] = useState<string | null>(null);
  const [sqlConnUrl, setSqlConnUrl] = useState<string>('');
  const [tileAugMsg, setTileAugMsg] = useState<string | null>(null);
  const [depthModels, setDepthModels] = useState<{ model_id: string; display_name: string; depth_type: string; available: boolean; unavailable_reason: string | null }[]>([]);
  const [depthModelChoice, setDepthModelChoice] = useState<string>('depth-anything-v2-large');
  const [depthOutDir, setDepthOutDir] = useState<string>('depth_maps');
  const [depthColormap, setDepthColormap] = useState<'inferno' | 'viridis' | 'plasma' | 'magma' | 'grayscale'>('inferno');
  const [depthRunning, setDepthRunning] = useState<boolean>(false);
  const [depthPreviews, setDepthPreviews] = useState<string[]>([]);
  const [depthStatus, setDepthStatus] = useState<string | null>(null);
  const [detModelChoice, setDetModelChoice] = useState<string>('grounding-dino-tiny');
  const [detPrompt, setDetPrompt] = useState<string>('"person", "car", "phone", "cup"');
  const [detMaxBoxes, setDetMaxBoxes] = useState<number>(30);
  const [detThreshold, setDetThreshold] = useState<number>(0.3);
  const [detOutDir, setDetOutDir] = useState<string>('grounding_dino_boxes');
  const [detRunning, setDetRunning] = useState<boolean>(false);
  const [detPreviews, setDetPreviews] = useState<string[]>([]);
  const [detStatus, setDetStatus] = useState<string | null>(null);
  const [detModels, setDetModels] = useState<{ model_id: string; display_name: string; supported_modes: string[]; available: boolean; unavailable_reason: string | null }[]>([]);
  const [boxExportFmt, setBoxExportFmt] = useState<'coco' | 'yolo' | 'label_studio'>('coco');
  const [boxExportOut, setBoxExportOut] = useState<string | null>(null);
  const [tideOut, setTideOut] = useState<{ precision: number; recall: number; counts: Record<string, number> } | null>(null);
  const [optIterations, setOptIterations] = useState<number>(6);
  const [optPresetName, setOptPresetName] = useState<string>('');
  const [optRunning, setOptRunning] = useState<boolean>(false);
  const [optResult, setOptResult] = useState<{
    baseline_metrics: { precision: number; recall: number; f1: number };
    best_metrics: { precision: number; recall: number; f1: number };
    f1_gain: number;
    best_config: { box_threshold: number; max_boxes: number; text_prompt: string; prompt_suggestions: string[] };
    iterations_run: number;
    history: { iteration: number; box_threshold: number; max_boxes: number; precision: number; recall: number; f1: number; dominant_error: string; action: string; kept: boolean }[];
    saved_preset: { id: string; name: string } | null;
  } | null>(null);
  const [tideGtJson, setTideGtJson] = useState<string>(
    JSON.stringify(
      [
        { label: 'person', box_xyxy: [100, 80, 220, 300] },
        { label: 'car', box_xyxy: [320, 140, 500, 250] },
        { label: 'cup', box_xyxy: [50, 60, 95, 120] },
      ],
      null,
      2
    )
  );
  const [tidePredJson, setTidePredJson] = useState<string>(
    JSON.stringify(
      [
        { label: 'person', box_xyxy: [105, 82, 223, 297], score: 0.94 },
        { label: 'person', box_xyxy: [108, 84, 223, 294], score: 0.62 },
        { label: 'truck', box_xyxy: [322, 142, 497, 250], score: 0.81 },
        { label: 'bottle', box_xyxy: [400, 200, 440, 290], score: 0.55 },
      ],
      null,
      2
    )
  );
  const [tideIou, setTideIou] = useState<number>(0.5);

  // Copilot & MCP State (BYOM: Local Open-Weight or Cloud API)
  const [llmProvider, setLlmProvider] = useState<'deterministic_local' | 'ollama' | 'vllm' | 'openai' | 'gemini'>('ollama');
  const [llmEndpoint, setLlmEndpoint] = useState<string>('http://127.0.0.1:11434/v1');
  const [llmModel, setLlmModel] = useState<string>('qwen2.5:7b');
  const [llmApiKey, setLlmApiKey] = useState<string>('');
  const [copilotPrompt, setCopilotPrompt] = useState<string>('Extract frames at 2 fps, run dataset QC, and create a train/val/test split');
  const [copilotPlan, setCopilotPlan] = useState<{
    id: string;
    plan_hash: string;
    provider: string;
    model: string;
    status: string;
    requires_approval: boolean;
    steps: { tool: string; requires_approval: boolean; arguments: Record<string, unknown> }[];
  } | null>(null);
  const [copilotDispatched, setCopilotDispatched] = useState<{ tool: string; status: string; job_id?: string; count?: number; reason?: string; note?: string }[]>([]);
  const [mcpInfo, setMcpInfo] = useState<{ server_name: string; transport: string; tools: { name: string; description: string; requires_approval: boolean }[] } | null>(null);
  const [llmStatus, setLlmStatus] = useState<{ connected: boolean; message: string; available_models?: string[] } | null>(null);
  const [arenaRes, setArenaRes] = useState<{ total_tasks: number; passed: number; pass_rate: number; unauthorized_operations_executed: number } | null>(null);
  const [modelObj, setModelObj] = useState<'speed_first' | 'accuracy_first' | 'memory_constrained'>('speed_first');
  const [modelVram, setModelVram] = useState<number>(16);
  const [modelRec, setModelRec] = useState<{ recommended: { model_id: string; est_vram_gb: number; modes: string[] }; note: string } | null>(null);
  const [alQueue, setAlQueue] = useState<{ image: string; score: number; uncertainty: number }[]>([]);
  const [chatDrawerOpen, setChatDrawerOpen] = useState<boolean>(false);
  const [theme, setTheme] = useState<'system' | 'light' | 'dark'>(
    () => (localStorage.getItem('visionops_theme') as 'system' | 'light' | 'dark') || 'system'
  );

  useEffect(() => {
    localStorage.setItem('visionops_theme', theme);
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const apply = () => {
      const isDark = theme === 'dark' || (theme === 'system' && mq.matches);
      document.documentElement.classList.toggle('dark', isDark);
    };
    apply();
    mq.addEventListener('change', apply);
    return () => mq.removeEventListener('change', apply);
  }, [theme]);

  // Jobs
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [expandedJob, setExpandedJob] = useState<{ id: string; images: string[]; manifests: string[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function extractAndSelectFrames(targetVid: string, folderPrefix: string, filePrefix: string) {
    setSamExtractingVideo(true);
    setError(null);
    try {
      const uniqueSuffix = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
      const outFolder = `${folderPrefix}_${uniqueSuffix}`;
      const res = await api.submitJob({
        operation: 'video.extract',
        input_root_alias: 'input',
        output_root_alias: 'output',
        output_relative_dir: outFolder,
        source_paths: [targetVid],
        mode: 'every_nth',
        every_nth: samVideoEveryNth,
        target_fps: 2,
        offset: 0,
        naming: { prefix: filePrefix, suffix: '', zero_pad: 5, start_index: 0, include_source_stem: true, image_format: 'jpg' },
      });
      const jobId = res.job.id;
      for (let attempt = 0; attempt < 60; attempt++) {
        await new Promise((r) => setTimeout(r, 600));
        const jobsRes = await api.jobs();
        const curJob = jobsRes.items.find((j) => j.id === jobId);
        if (curJob && curJob.status === 'failed') {
          setError(`Frame extraction failed: ${curJob.error_message || 'Unknown error'}`);
          return;
        }
        if (curJob && curJob.status === 'cancelled') {
          setError('Frame extraction was cancelled.');
          return;
        }
        if (curJob && curJob.status === 'completed') {
          const art = await api.jobArtifacts(jobId);
          const finalImages = (art.images || []).filter((rel) => !rel.split('/').some((seg) => seg.startsWith('.')));
          if (finalImages.length === 0) {
            setError('Frame extraction completed, but 0 frames were produced. Try lowering "Sample Every Nth Frame".');
            return;
          }
          setImgRoot('output');
          setSelectedImages(finalImages.map((rel) => `${outFolder}/${rel}`));
          api.images('output').then((imgs) => setImageEntries(imgs.items)).catch(() => {});
          return;
        }
      }
      setError('Frame extraction is still running — check Jobs & Gallery or click Load Frames again.');
    } catch (err) {
      setError(String(err));
    } finally {
      setSamExtractingVideo(false);
    }
  }

  const loadAll = async () => {
    try {
      const [r, d, s, imgs, j, p] = await Promise.all([
        api.ready(),
        api.devices(),
        api.sources(),
        api.images(imgRoot),
        api.jobs(),
        api.presets(),
      ]);
      setReady(r.ready);
      setDeviceNote(d.note);
      setSources(s.items);
      api.sources('', 'output').then((ov) => setOutputVideos(ov.items)).catch(() => {});
      if (s.items.length > 0 && selected.length === 0) setSelected([s.items[0].relative_path]);
      setImageEntries(imgs.items);
      if (imgs.items.length > 0 && selectedImages.length === 0) {
        setSelectedImages(imgs.items.slice(0, 30).map((i) => i.relative_path));
      }
      setJobs(j.items);
      setPresets(p.items);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to connect to VisionOps API');
    }
  };

  useEffect(() => {
    loadAll();
    const timer = setInterval(() => {
      api.jobs().then((j) => setJobs(j.items)).catch(() => {});
    }, 3000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    const stem = selected[0] ? selected[0].split('/').pop()!.replace(/\.[^.]+$/, '') : 'sample_clip';
    api
      .previewNames({
        source_stem: stem,
        count: 4,
        naming: { prefix, suffix: '', zero_pad: zeroPad, start_index: 0, include_source_stem: true, image_format: imageFormat },
      })
      .then((res) => setNamePreview(res.samples))
      .catch(() => {});
  }, [selected, prefix, zeroPad, imageFormat]);

  useEffect(() => {
    if (tab === 'image' || tab === 'dataset' || tab === 'pipelines') {
      api.images(imgRoot).then((res) => {
        setImageEntries(res.items);
        setSelectedImages(res.items.slice(0, 30).map((i) => i.relative_path));
      }).catch(() => {});
    }
    if (tab === 'segmentation') api.models().then((res) => setModels(res.models)).catch(() => {});
    if (tab === 'auto_depth' || tab === 'auto_detect') {
      api.depthModels().then((res) => setDepthModels(res.models)).catch(() => {});
      api.detectionModels().then((res) => setDetModels(res.models)).catch(() => {});
    }
    if (tab === 'conversion') api.conversionCapabilities().then((res) => setConvCaps(res.capabilities)).catch(() => {});
    if (tab === 'copilot') api.mcpManifest().then((res) => setMcpInfo(res)).catch(() => {});
  }, [tab, imgRoot]);

  const handleExtractSyncedHardFrame = async () => {
    if (!cmpRawVideo) return;
    setError(null);
    const ts = predVideoRef.current?.currentTime ?? rawVideoRef.current?.currentTime ?? 0;
    try {
      const res = await api.extractHardFrame({
        raw_root_alias: 'input',
        raw_relative_path: cmpRawVideo,
        pred_root_alias: cmpPredRoot,
        pred_relative_path: cmpPredVideo || null,
        timestamp_seconds: ts,
        output_root_alias: 'output',
        output_folder_name: cmpFolder.trim() || 'hard_frames_raw',
        pred_output_folder_name: cmpPredOutFolder.trim() || 'hard_frames_seg',
        prefix: cmpPrefix,
        image_format: cmpFormat,
        failure_reason: cmpReason,
      });
      setCmpExtracted((prev) => [res.record, ...prev]);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Hard-frame extraction failed');
    }
  };

  useEffect(() => {
    if (tab !== 'extract' || videoSubTab !== 'compare') return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      const step = 1 / 30;
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        const nextT = (predVideoRef.current?.currentTime ?? rawVideoRef.current?.currentTime ?? 0) + step;
        if (predVideoRef.current) predVideoRef.current.currentTime = nextT;
        if (rawVideoRef.current) rawVideoRef.current.currentTime = nextT;
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        const prevT = Math.max(0, (predVideoRef.current?.currentTime ?? rawVideoRef.current?.currentTime ?? 0) - step);
        if (predVideoRef.current) predVideoRef.current.currentTime = prevT;
        if (rawVideoRef.current) rawVideoRef.current.currentTime = prevT;
      } else if (e.key.toLowerCase() === 'e' || e.key.toLowerCase() === 'f') {
        e.preventDefault();
        handleExtractSyncedHardFrame();
      } else if (e.key === ' ') {
        e.preventDefault();
        if (predVideoRef.current) {
          if (predVideoRef.current.paused) {
            predVideoRef.current.play().catch(() => {});
            rawVideoRef.current?.play().catch(() => {});
          } else {
            predVideoRef.current.pause();
            rawVideoRef.current?.pause();
          }
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [tab, videoSubTab, cmpRawVideo, cmpPredVideo, cmpFolder, cmpPredOutFolder, cmpPrefix, cmpFormat, cmpReason]);

  const applyPreset = (preset: { operation: string; config: Record<string, unknown> }) => {
    const c = preset.config;
    if (preset.operation === 'video.extract') {
      if (c.mode === 'every_nth' || c.mode === 'fps') setMode(c.mode);
      if (typeof c.every_nth === 'number') setEveryNth(c.every_nth);
      if (typeof c.target_fps === 'number') setTargetFps(c.target_fps);
      if (c.image_format === 'jpg' || c.image_format === 'png' || c.image_format === 'webp') setImageFormat(c.image_format);
    } else if (preset.operation === 'image.transform') {
      if (c.resize_mode === 'none' || c.resize_mode === 'exact' || c.resize_mode === 'fit' || c.resize_mode === 'letterbox') setImgResizeMode(c.resize_mode);
      if (typeof c.width === 'number') setImgWidth(c.width);
      if (typeof c.height === 'number') setImgHeight(c.height);
      if (c.output_format === 'jpg' || c.output_format === 'png' || c.output_format === 'webp') setImgFormat(c.output_format);
    }
  };

  const handleSubmitVideo = async () => {
    if (selected.length === 0) return setError('Select at least one video first.');
    setSubmitting(true);
    setError(null);
    try {
      await api.submitJob({
        operation: 'video.extract',
        input_root_alias: 'input',
        output_root_alias: 'output',
        output_relative_dir: outputDir.trim() || 'dataset_run_01',
        source_paths: selected,
        mode,
        every_nth: everyNth,
        target_fps: targetFps,
        offset: 0,
        naming: { prefix, suffix: '', zero_pad: zeroPad, start_index: 0, include_source_stem: true, image_format: imageFormat },
      });
      setJobs((await api.jobs()).items);
      setTab('jobs');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to submit job');
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmitImage = async () => {
    if (selectedImages.length === 0) return setError('Select at least one image first.');
    setSubmitting(true);
    setError(null);
    try {
      await api.submitJob({
        operation: 'image.transform',
        input_root_alias: imgRoot,
        output_root_alias: 'output',
        output_relative_dir: imgOutputDir.trim() || 'image_studio_run_01',
        source_paths: selectedImages,
        resize_mode: imgResizeMode,
        width: imgResizeMode === 'none' ? null : imgWidth,
        height: imgResizeMode === 'none' ? null : imgHeight,
        rotate_deg: imgRotate,
        flip_horizontal: imgFlipH,
        flip_vertical: imgFlipV,
        color_mode: imgColor,
        output_format: imgFormat,
        quality: 90,
      });
      setJobs((await api.jobs()).items);
      setTab('jobs');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to submit image job');
    } finally {
      setSubmitting(false);
    }
  };

  const completedJobsCount = jobs.filter((j) => j.status === 'completed').length;

  useEffect(() => {
    if (tab !== 'live_inference' && tab !== 'integrations' && tab !== 'auto_depth' && tab !== 'auto_detect' && tab !== 'conversion') return;
    api.inferenceModels().then((r) => {
      setInfModels(r.models);
      setInfConfigs(r.configs || []);
    }).catch(() => {});
    api.inferenceRuns().then((r) => {
      setInfRuns(r.runs);
      if (r.runs.length > 0 && !infActiveRun) setInfActiveRun(r.runs[0]);
      if (r.runs.length > 0 && !mlfRunId) setMlfRunId(r.runs[0].run_id);
    }).catch(() => {});
    if (!infSelectedVideo && sources.length > 0) {
      setInfSelectedVideo(sources[0].relative_path);
    }
  }, [tab, sources]);

  const navGroups: { label: string; items: { id: Tab; title: string; icon: typeof Film; badge?: string }[] }[] = [
    {
      label: 'Workspace',
      items: [{ id: 'dashboard', title: 'Overview', icon: LayoutDashboard }],
    },
    {
      label: 'Data Engine',
      items: [
        { id: 'extract', title: 'Video Studio', icon: Film, badge: String(sources.length) },
        { id: 'image', title: 'Image Studio', icon: ImageIcon, badge: String(imageEntries.length) },
        { id: 'dataset', title: 'Dataset & QC', icon: Database },
        { id: 'pipelines', title: 'Pipelines & Files', icon: GitBranch },
      ],
    },
    {
      label: 'AI & Deployment',
      items: [
        { id: 'segmentation', title: 'Auto Segment', icon: Scan },
        { id: 'auto_depth', title: 'Auto Depth', icon: Layers },
        { id: 'auto_detect', title: 'Auto Detect', icon: Sparkles },
        { id: 'live_inference', title: 'Live Inference & Metrics', icon: Play, badge: infRuns.length ? String(infRuns.length) : undefined },
        { id: 'tide_eval', title: 'Model Evaluation (TIDE)', icon: ShieldCheck },
        { id: 'conversion', title: 'Conversion Studio', icon: Wrench },
      ],
    },
    {
      label: 'Operations',
      items: [
        { id: 'copilot', title: 'Agent & MCP', icon: Code2 },
        { id: 'integrations', title: 'Integrations Hub', icon: HardDrive },
        { id: 'jobs', title: 'Jobs & Gallery', icon: Activity, badge: String(jobs.length) },
      ],
    },
  ];

  const tabTitles: Record<Tab, { title: string; subtitle: string }> = {
    dashboard: { title: 'Workspace Overview', subtitle: 'Monitor storage roots, launch workflows, and inspect recent durable jobs.' },
    extract: { title: 'Video Studio', subtitle: 'Extract frames or compare raw vs. segmentation videos side-by-side.' },
    image: { title: 'Image Studio', subtitle: 'Visual batch image transforms with exact inverse-coordinate provenance.' },
    dataset: { title: 'Dataset Builder & QC', subtitle: 'Source-grouped train/val/test splits and automated corruption/duplicate/blur checks.' },
    pipelines: { title: 'Pipelines & Safe File Manager', subtitle: 'Chain multi-stage workflows or execute collision-checked batch renames.' },
    segmentation: { title: 'Auto Segment & Label Studio Export', subtitle: 'Automatic SAM 2 segmentation with polygon controls, overlay frames, and Label Studio export.' },
    auto_depth: { title: 'Auto Depth', subtitle: 'Generate 16-bit lossless depth maps and colorized depth previews using Depth Anything V2 or custom models.' },
    auto_detect: { title: 'Auto Detect', subtitle: 'Automatic bounding-box detection using Grounding DINO, RT-DETR-Large, or custom uploaded models, plus COCO/YOLO/Label Studio export.' },
    live_inference: { title: 'Live Video Inference & MLflow-Style Metrics', subtitle: 'Load local trained weights (.pt/.onnx/.safetensors), run video inference, and compare per-frame latency & confidence charts.' },
    tide_eval: { title: 'Model Evaluation (TIDE Diagnostics)', subtitle: 'Pinpoint why object detectors lose accuracy: Classification, Localization, Duplicate, Background, and Missed errors.' },
    conversion: { title: 'Conversion Studio', subtitle: 'PyTorch → ONNX → TensorRT runtime qualification and parity verification.' },
    copilot: { title: 'VisionOps Agent & MCP', subtitle: 'Connect open-weight local LLMs (Ollama/vLLM) or OpenAI/Gemini APIs to plan and execute MCP workflows.' },
    integrations: { title: 'Integrations Hub', subtitle: 'Connect MinIO/S3 buckets, push polygons directly to Label Studio, sync runs to MLflow, and export to SQL databases.' },
    jobs: { title: 'Jobs & Artifact Gallery', subtitle: 'Durable background job queue with live status, cancel/retry, and visual output inspection.' },
  };

  return (
    <div className="flex h-screen overflow-hidden bg-slate-50 text-slate-900">
      {/* Executive Dark Sidebar */}
      <aside className="flex w-64 shrink-0 flex-col bg-slate-950 text-slate-300">
        <div className="flex items-center gap-3 border-b border-slate-800/80 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-md shadow-indigo-950/50">
            <Layers className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">VisionOps Studio</div>
            <div className="text-[11px] font-medium text-slate-400">v1.0 · Open Source</div>
          </div>
        </div>

        <nav className="flex-1 space-y-6 overflow-y-auto px-3 py-5">
          {navGroups.map((group) => (
            <div key={group.label}>
              <div className="mb-2 px-3 text-[10px] font-semibold tracking-widest text-slate-500 uppercase">{group.label}</div>
              <div className="space-y-0.5">
                {group.items.map(({ id, title, icon: Icon, badge }) => {
                  const active = tab === id;
                  return (
                    <button
                      key={id}
                      onClick={() => setTab(id)}
                      className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-[13px] font-medium transition ${
                        active
                          ? 'bg-indigo-600/20 text-white ring-1 ring-indigo-500/40'
                          : 'text-slate-400 hover:bg-slate-900 hover:text-slate-100'
                      }`}
                    >
                      <span className="flex items-center gap-2.5">
                        <Icon className={`h-4 w-4 ${active ? 'text-indigo-400' : 'text-slate-500'}`} />
                        {title}
                      </span>
                      {badge && (
                        <span className={`rounded-md px-1.5 py-0.5 text-[11px] tabular-nums ${active ? 'bg-indigo-500/30 text-indigo-200' : 'bg-slate-800 text-slate-400'}`}>
                          {badge}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className="border-t border-slate-800/80 p-4">
          <div className="rounded-xl bg-slate-900/90 p-3 ring-1 ring-slate-800">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">Engine Status</span>
              <span className={`inline-flex items-center gap-1.5 font-semibold ${ready ? 'text-emerald-400' : 'text-amber-400'}`}>
                <span className={`h-1.5 w-1.5 rounded-full ${ready ? 'bg-emerald-400' : 'bg-amber-400'}`} />
                {ready ? 'Online' : 'Checking'}
              </span>
            </div>
            <div title={deviceNote} className="flex items-center gap-1.5 text-[11px] text-slate-400">
              <Cpu className="h-3.5 w-3.5 text-slate-500" />
              CPU Worker Active · SQLite
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Top Command Bar */}
        <header className="flex h-16 shrink-0 items-center justify-between border-b border-slate-200 bg-white px-8">
          <div className="flex items-center gap-2 text-sm">
            <span className="font-medium text-slate-400">VisionOps</span>
            <ChevronRight className="h-4 w-4 text-slate-300" />
            <span className="font-semibold text-slate-900">{tabTitles[tab].title}</span>
          </div>
          <div className="flex items-center gap-3">
            <select
              value={theme}
              onChange={(e) => setTheme(e.target.value as 'system' | 'light' | 'dark')}
              aria-label="Theme"
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700"
            >
              <option value="system">Theme: System</option>
              <option value="dark">Theme: Dark</option>
              <option value="light">Theme: Light</option>
            </select>
            <button
              onClick={() => setChatDrawerOpen((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold shadow-2xs transition ${
                chatDrawerOpen ? 'bg-indigo-600 text-white' : 'bg-indigo-50 text-indigo-700 hover:bg-indigo-100'
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              {chatDrawerOpen ? 'Close Agent Chat' : 'Ask Agent'}
            </button>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" /> Root-Scoped Safe I/O
            </span>
            <button
              type="button"
              onClick={async () => {
                try {
                  const res = await fetch('/api/v1/diagnostics/logs/export');
                  if (!res.ok) throw new Error(`HTTP ${res.status}`);
                  const text = await res.text();
                  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement('a');
                  a.href = url;
                  a.download = 'visionops_diagnostics.log';
                  document.body.appendChild(a);
                  a.click();
                  a.remove();
                  URL.revokeObjectURL(url);
                } catch (err) {
                  setError(`Export logs failed: ${String(err)}`);
                }
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-2xs transition hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5 text-emerald-600" /> Export Logs
            </button>
            <a
              href="https://visionops-studio.readthedocs.io/en/latest/?badge=latest"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-2xs transition hover:bg-slate-50"
            >
              <Bookmark className="h-3.5 w-3.5 text-indigo-600" /> Docs
            </a>
            <button
              onClick={loadAll}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-2xs transition hover:bg-slate-50"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Sync
            </button>
          </div>
        </header>

        {/* Scrollable Workspace Body */}
        <main className="flex-1 overflow-y-auto px-8 py-7">
          <div className="mx-auto max-w-6xl space-y-6">
            {error && (
              <div className="flex items-center justify-between rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
                <span>{error}</span>
                <button onClick={() => setError(null)} className="text-xs font-semibold underline">Dismiss</button>
              </div>
            )}

            {/* DASHBOARD OVERVIEW */}
            {tab === 'dashboard' && (
              <div className="space-y-6">
                {/* KPI Cards */}
                <div className="grid gap-4 sm:grid-cols-4">
                  {[
                    { label: 'Input Videos', value: sources.length, sub: 'Approved input root', icon: Film, color: 'text-indigo-600 bg-indigo-50' },
                    { label: 'Indexed Images', value: imageEntries.length, sub: 'Output & dataset frames', icon: ImageIcon, color: 'text-violet-600 bg-violet-50' },
                    { label: 'Completed Jobs', value: completedJobsCount, sub: `${jobs.length} total durable runs`, icon: CheckCircle2, color: 'text-emerald-600 bg-emerald-50' },
                    { label: 'Storage Roots', value: '2', sub: 'input (RO) · output (RW)', icon: HardDrive, color: 'text-slate-700 bg-slate-100' },
                  ].map((kpi) => (
                    <div key={kpi.label} className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-2xs">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold tracking-wide text-slate-500 uppercase">{kpi.label}</span>
                        <span className={`flex h-8 w-8 items-center justify-center rounded-lg ${kpi.color}`}>
                          <kpi.icon className="h-4 w-4" />
                        </span>
                      </div>
                      <div className="mt-3 text-2xl font-bold tracking-tight text-slate-900 tabular-nums">{kpi.value}</div>
                      <div className="mt-1 text-xs text-slate-500">{kpi.sub}</div>
                    </div>
                  ))}
                </div>

                {/* Quick Launch Workflows */}
                <div>
                  <h2 className="mb-3 text-sm font-semibold text-slate-900">Quick-Launch Workflows</h2>
                  <div className="grid gap-4 sm:grid-cols-3">
                    {[
                      { id: 'extract' as Tab, title: 'Extract Video Frames', desc: 'Sample frames by Nth frame or FPS with atomic manifests.', icon: Film },
                      { id: 'image' as Tab, title: 'Visual Image Studio', desc: 'Letterbox, resize, rotate, and convert images with provenance.', icon: ImageIcon },
                      { id: 'pipelines' as Tab, title: 'Run 4-Stage Pipeline', desc: 'Chain Extract → Transform → QC → Split in one click.', icon: GitBranch },
                    ].map((card) => (
                      <button
                        key={card.id}
                        onClick={() => setTab(card.id)}
                        className="group flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-5 text-left shadow-2xs transition hover:border-indigo-300 hover:shadow-md"
                      >
                        <div>
                          <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-slate-900 text-white transition group-hover:bg-indigo-600">
                            <card.icon className="h-5 w-5" />
                          </div>
                          <div className="text-sm font-semibold text-slate-900">{card.title}</div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-500">{card.desc}</p>
                        </div>
                        <div className="mt-4 inline-flex items-center gap-1 text-xs font-semibold text-indigo-600">
                          Open Studio <ArrowRight className="h-3.5 w-3.5 transition group-hover:translate-x-0.5" />
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Recent Jobs Table */}
                <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                  <div className="flex items-center justify-between border-b border-slate-100 px-6 py-4">
                    <h2 className="text-sm font-semibold text-slate-900">Recent Durable Jobs</h2>
                    <button onClick={() => setTab('jobs')} className="text-xs font-semibold text-indigo-600 hover:text-indigo-700">
                      View All →
                    </button>
                  </div>
                  {jobs.length === 0 ? (
                    <div className="p-8 text-center text-sm text-slate-500">No jobs recorded yet. Launch a workflow above to get started.</div>
                  ) : (
                    <table className="w-full text-left text-sm">
                      <thead className="bg-slate-50/80 text-xs font-semibold text-slate-500 uppercase">
                        <tr>
                          <th className="px-6 py-3">Operation</th>
                          <th className="px-6 py-3">Status</th>
                          <th className="px-6 py-3">Output</th>
                          <th className="px-6 py-3 text-right">Duration</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {jobs.slice(0, 5).map((j) => (
                          <tr key={j.id} className="hover:bg-slate-50/70">
                            <td className="px-6 py-3 font-medium text-slate-900">
                              {j.operation} <span className="ml-1.5 font-mono text-xs text-slate-400">{j.id.slice(0, 8)}</span>
                            </td>
                            <td className="px-6 py-3"><StatusBadge status={j.status} /></td>
                            <td className="px-6 py-3 font-mono text-xs text-slate-600">{j.result?.output_relative_dir ?? '—'}</td>
                            <td className="px-6 py-3 text-right text-xs text-slate-600 tabular-nums">
                              {j.result?.elapsed_seconds !== undefined ? `${j.result.elapsed_seconds}s` : '—'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </section>
              </div>
            )}

            {/* VIDEO STUDIO — SUB-TABS: EXTRACT FRAMES | SIDE-BY-SIDE COMPARE */}
            {tab === 'extract' && (
              <div className="space-y-5">
                <div className="inline-flex rounded-xl border border-slate-200 bg-white p-1 shadow-2xs">
                  <button
                    onClick={() => setVideoSubTab('extract')}
                    className={`rounded-lg px-4 py-1.5 text-xs font-semibold transition ${
                      videoSubTab === 'extract' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Extract Frames
                  </button>
                  <button
                    onClick={() => setVideoSubTab('compare')}
                    className={`rounded-lg px-4 py-1.5 text-xs font-semibold transition ${
                      videoSubTab === 'compare' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Side-by-Side Compare &amp; Hard Frames
                  </button>
                </div>

                {videoSubTab === 'extract' && (
              <div className="grid gap-6 lg:grid-cols-12">
                {/* Left 7 cols: Media Browser & Live Preview */}
                <div className="space-y-6 lg:col-span-7">
                  <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                    <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-5 py-4">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-900">Source Media Browser</h2>
                        <p className="text-xs text-slate-500">Mounted root: <code className="font-mono">data/input</code> (set via <code className="font-mono">VISIONOPS_INPUT_ROOT</code>)</p>
                      </div>
                      <div className="flex items-center gap-2">
                        <label className="cursor-pointer rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                          {uploadingVideo ? 'Uploading...' : '+ Upload Video(s)'}
                          <input
                            type="file"
                            accept=".mp4,.mov,.avi,.mkv,.webm,.mpeg,.mpg,.ts"
                            multiple
                            disabled={uploadingVideo}
                            className="hidden"
                            onChange={async (e) => {
                              const files = Array.from(e.target.files || []);
                              if (files.length === 0) return;
                              setUploadingVideo(true);
                              setError(null);
                              try {
                                const uploadedPaths: string[] = [];
                                for (const f of files) {
                                  const res = await api.uploadVideo(f);
                                  uploadedPaths.push(res.relative_path);
                                }
                                const refreshed = await api.sources(sourceSubdir);
                                setSources(refreshed.items);
                                setSelected((prev) => Array.from(new Set([...prev, ...uploadedPaths])));
                              } catch (err) {
                                setError(err instanceof Error ? err.message : 'Upload failed');
                              } finally {
                                setUploadingVideo(false);
                                e.target.value = '';
                              }
                            }}
                          />
                        </label>
                        <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-semibold text-indigo-700">
                          {selected.length} selected
                        </span>
                      </div>
                    </div>

                    {/* Folder Path Filter Bar */}
                    <div className="flex items-center gap-2 border-b border-slate-100 bg-slate-50/70 px-5 py-2.5">
                      <span className="font-mono text-xs text-slate-400">input/</span>
                      <input
                        type="text"
                        value={sourceSubdir}
                        onChange={(e) => setSourceSubdir(e.target.value)}
                        placeholder="Optional subfolder path (e.g. uploads or camera_01)"
                        className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1 font-mono text-xs text-slate-800"
                      />
                      <button
                        type="button"
                        onClick={async () => {
                          setError(null);
                          try {
                            const res = await api.sources(sourceSubdir.trim());
                            setSources(res.items);
                          } catch (err) {
                            setError(err instanceof Error ? err.message : 'Folder scan failed');
                          }
                        }}
                        className="shrink-0 rounded-lg border border-slate-200 bg-white px-3 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                      >
                        Scan Folder
                      </button>
                    </div>
                    {sources.length === 0 ? (
                      <div className="p-8 text-center text-sm text-slate-500">
                        No videos in <code className="font-mono text-xs">data/input</code>. Run <code className="font-mono text-xs">python scripts/generate_fixtures.py</code>.
                      </div>
                    ) : (
                      <div className="divide-y divide-slate-100">
                        {sources.map((src) => {
                          const isChecked = selected.includes(src.relative_path);
                          return (
                            <div key={src.relative_path} className={`flex items-center justify-between px-5 py-3.5 transition ${isChecked ? 'bg-indigo-50/40' : 'hover:bg-slate-50'}`}>
                              <label className="flex cursor-pointer items-center gap-3">
                                <input
                                  type="checkbox"
                                  checked={isChecked}
                                  onChange={() =>
                                    setSelected((prev) =>
                                      prev.includes(src.relative_path) ? prev.filter((p) => p !== src.relative_path) : [...prev, src.relative_path]
                                    )
                                  }
                                  className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                                />
                                <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-slate-100 text-slate-600">
                                  <Film className="h-4 w-4" />
                                </div>
                                <div>
                                  <div className="text-sm font-medium text-slate-900">{src.relative_path}</div>
                                  <div className="text-xs text-slate-500 tabular-nums">{formatBytes(src.size_bytes)} · {src.extension.toUpperCase()}</div>
                                </div>
                              </label>
                              <button
                                onClick={async () => {
                                  try {
                                    const res = await api.probe(src.relative_path);
                                    setProbed({ path: src.relative_path, meta: res.metadata });
                                  } catch (e) { setError(e instanceof Error ? e.message : 'Probe failed'); }
                                }}
                                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:border-indigo-300 hover:text-indigo-700"
                              >
                                Inspect
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </section>

                  {sources.length > 0 && (
                    <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                      <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3">
                        <div className="truncate text-xs font-semibold text-slate-900">
                          Video Preview ({Math.min(previewVideoIdx + 1, sources.length)} / {sources.length}):{' '}
                          <code className="font-mono text-indigo-700">{sources[Math.min(previewVideoIdx, sources.length - 1)]?.relative_path}</code>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={previewVideoIdx <= 0}
                            onClick={() => setPreviewVideoIdx((i) => Math.max(0, i - 1))}
                            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                          >
                            ← Prev
                          </button>
                          <button
                            type="button"
                            disabled={previewVideoIdx >= sources.length - 1}
                            onClick={() => setPreviewVideoIdx((i) => Math.min(sources.length - 1, i + 1))}
                            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                          >
                            Next →
                          </button>
                        </div>
                      </div>
                      <div className="bg-slate-950">
                        <video
                          key={sources[Math.min(previewVideoIdx, sources.length - 1)]?.relative_path}
                          controls
                          src={`/api/v1/media/preview?root_alias=input&relative_path=${encodeURIComponent(
                            sources[Math.min(previewVideoIdx, sources.length - 1)]?.relative_path || ''
                          )}`}
                          className="aspect-video max-h-[340px] w-full"
                        />
                      </div>
                    </section>
                  )}

                  {probed && (
                    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-3 flex items-center justify-between">
                        <span className="text-xs font-semibold tracking-wide text-slate-500 uppercase">FFprobe Stream Metadata</span>
                        <span className="font-mono text-xs text-slate-500">{probed.path}</span>
                      </div>
                      <div className="grid grid-cols-4 gap-3">
                        {[
                          ['Resolution', `${probed.meta.width}×${probed.meta.height}`],
                          ['Frame Rate', `${probed.meta.avg_fps?.toFixed(2) ?? 'N/A'} FPS`],
                          ['Duration', `${probed.meta.duration_seconds?.toFixed(2) ?? 'N/A'}s`],
                          ['Codec', probed.meta.codec ?? 'N/A'],
                        ].map(([k, v]) => (
                          <div key={k} className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200/70">
                            <div className="text-[11px] text-slate-500">{k}</div>
                            <div className="mt-0.5 text-sm font-bold text-slate-900 tabular-nums">{v}</div>
                          </div>
                        ))}
                      </div>
                    </section>
                  )}

                  {namePreview.length > 0 && (
                    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-2.5 flex items-center gap-2 text-xs font-semibold tracking-wide text-slate-500 uppercase">
                        <FolderOpen className="h-3.5 w-3.5 text-indigo-500" /> Live Output Naming Preview
                      </div>
                      <div className="space-y-1.5 font-mono text-xs text-slate-700">
                        {namePreview.map((n) => (
                          <div key={n} className="rounded-lg bg-slate-50 px-3 py-1.5 ring-1 ring-slate-200/60">
                            output/{outputDir}/{n}
                          </div>
                        ))}
                      </div>
                    </section>
                  )}
                </div>

                {/* Right 5 cols: Configuration Inspector */}
                <div className="lg:col-span-5">
                  <section className="sticky top-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-4 text-sm font-semibold text-slate-900">Extraction Inspector</h2>

                    {presets.filter((p) => p.operation === 'video.extract').length > 0 && (
                      <div className="mb-5">
                        <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold text-slate-500 uppercase">
                          <Bookmark className="h-3 w-3" /> Quick Presets
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {presets.filter((p) => p.operation === 'video.extract').map((p) => (
                            <button
                              key={p.id}
                              onClick={() => applyPreset(p)}
                              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-indigo-400 hover:bg-indigo-50 hover:text-indigo-700"
                            >
                              {p.name}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="space-y-4">
                      <div>
                        <label className="mb-1.5 block text-xs font-semibold text-slate-700">Sampling Strategy</label>
                        <div className="grid grid-cols-2 gap-2">
                          <button onClick={() => setMode('every_nth')} className={`rounded-xl border px-3 py-2 text-xs font-semibold transition ${mode === 'every_nth' ? 'border-indigo-600 bg-indigo-50 text-indigo-700' : 'border-slate-200 text-slate-600 hover:bg-slate-50'}`}>
                            Every Nth Frame
                          </button>
                          <button onClick={() => setMode('fps')} className={`rounded-xl border px-3 py-2 text-xs font-semibold transition ${mode === 'fps' ? 'border-indigo-600 bg-indigo-50 text-indigo-700' : 'border-slate-200 text-slate-600 hover:bg-slate-50'}`}>
                            Target FPS
                          </button>
                        </div>
                      </div>

                      {mode === 'every_nth' ? (
                        <div>
                          <label className="mb-1.5 block text-xs font-semibold text-slate-700">Step Interval (Every Nth Frame)</label>
                          <input type="number" min={1} value={everyNth} onChange={(e) => setEveryNth(Math.max(1, Number(e.target.value)))} className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm tabular-nums" />
                        </div>
                      ) : (
                        <div>
                          <label className="mb-1.5 block text-xs font-semibold text-slate-700">Target Frames Per Second</label>
                          <input type="number" min={0.1} step={0.5} value={targetFps} onChange={(e) => setTargetFps(Math.max(0.1, Number(e.target.value)))} className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm tabular-nums" />
                        </div>
                      )}

                      <div>
                        <label className="mb-1.5 block text-xs font-semibold text-slate-700">Output Directory</label>
                        <FolderPickerInput value={outputDir} onChange={setOutputDir} placeholder="dataset_run_01" title="Select Video Studio Output Folder" />
                      </div>

                      <div className="grid grid-cols-3 gap-2">
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Prefix</label>
                          <input type="text" value={prefix} onChange={(e) => setPrefix(e.target.value)} className="w-full rounded-xl border border-slate-300 px-2.5 py-2 text-sm" />
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Zero Pad</label>
                          <input type="number" min={1} max={10} value={zeroPad} onChange={(e) => setZeroPad(Math.max(1, Number(e.target.value)))} className="w-full rounded-xl border border-slate-300 px-2.5 py-2 text-sm" />
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Format</label>
                          <select value={imageFormat} onChange={(e) => setImageFormat(e.target.value as 'jpg' | 'png' | 'webp')} className="w-full rounded-xl border border-slate-300 bg-white px-2.5 py-2 text-sm">
                            <option value="jpg">JPG</option><option value="png">PNG</option><option value="webp">WEBP</option>
                          </select>
                        </div>
                      </div>

                      <div className="space-y-2.5 pt-2">
                        <button
                          onClick={handleSubmitVideo}
                          disabled={submitting || selected.length === 0}
                          className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:opacity-50"
                        >
                          <Play className="h-4 w-4" />
                          {submitting ? 'Submitting Job...' : `Run Extraction (${selected.length} video${selected.length === 1 ? '' : 's'})`}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            const snippet = `from visionops.sdk.client import VisionOps\n\nwith VisionOps.from_env() as client:\n    job = client.video.extract_frames(\n        source_paths=${JSON.stringify(selected)},\n        output_relative_dir=${JSON.stringify(outputDir || 'dataset_run_01')},\n        mode=${JSON.stringify(mode)},\n        every_nth=${everyNth},\n        target_fps=${targetFps},\n        prefix=${JSON.stringify(prefix)},\n        image_format=${JSON.stringify(imageFormat)},\n    )\n    print(job.wait())`;
                            navigator.clipboard?.writeText(snippet).catch(() => {});
                            setCopiedSdk(true);
                            setTimeout(() => setCopiedSdk(false), 2000);
                          }}
                          className="flex w-full items-center justify-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <Code2 className="h-3.5 w-3.5" />
                          {copiedSdk ? 'Copied Python SDK Snippet!' : 'Copy as Python (SDK)'}
                        </button>
                      </div>
                    </div>
                  </section>
                </div>
              </div>
                )}

            {/* SIDE-BY-SIDE VIDEO COMPARE & HARD-FRAME EXTRACTOR (VO-048) */}
            {videoSubTab === 'compare' && (
              <div className="space-y-5">
                {/* Auto-Match Folder Loader */}
                <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                  <div className="mb-3 flex flex-wrap items-end gap-3">
                    <div className="flex-1 min-w-[180px]">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Segmentation Folder (under input/)</label>
                      <input type="text" value={cmpPredFolder} onChange={(e) => setCmpPredFolder(e.target.value)} placeholder="e.g. seg_videos" className="w-full rounded-lg border border-slate-300 px-3 py-1.5 font-mono text-xs" />
                    </div>
                    <div className="flex-1 min-w-[180px]">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Raw Videos Folder (under input/)</label>
                      <input type="text" value={cmpRawFolder} onChange={(e) => setCmpRawFolder(e.target.value)} placeholder="e.g. raw_videos" className="w-full rounded-lg border border-slate-300 px-3 py-1.5 font-mono text-xs" />
                    </div>
                    <button
                      onClick={async () => {
                        setError(null);
                        try {
                          const [rawRes, predRes] = await Promise.all([api.sources(cmpRawFolder.trim()), api.sources(cmpPredFolder.trim())]);
                          const rawMap = new Map(rawRes.items.map((i) => [i.name.toLowerCase(), i.relative_path]));
                          const pairs = predRes.items
                            .filter((p) => rawMap.has(p.name.toLowerCase()))
                            .map((p) => ({ name: p.name, raw: rawMap.get(p.name.toLowerCase())!, pred: p.relative_path }));
                          setCmpMatchedPairs(pairs);
                          if (pairs.length > 0) {
                            setCmpRawVideo(pairs[0].raw);
                            setCmpPredVideo(pairs[0].pred);
                          }
                        } catch (e) {
                          setError(e instanceof Error ? e.message : 'Folder matching failed');
                        }
                      }}
                      className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                    >
                      Load & Auto-Match Folders
                    </button>
                  </div>

                  {cmpMatchedPairs.length > 0 && (
                    <div className="mb-3 flex flex-wrap items-center gap-2 rounded-lg bg-indigo-50/70 px-3 py-2 text-xs">
                      <span className="font-semibold text-indigo-800">Auto-Matched ({cmpMatchedPairs.length}):</span>
                      {cmpMatchedPairs.map((pair) => (
                        <button
                          key={pair.name}
                          onClick={() => { setCmpRawVideo(pair.raw); setCmpPredVideo(pair.pred); }}
                          className={`rounded-md px-2.5 py-1 font-mono text-[11px] ${cmpPredVideo === pair.pred ? 'bg-indigo-600 text-white' : 'bg-white text-slate-700 ring-1 ring-slate-200'}`}
                        >
                          {pair.name}
                        </button>
                      ))}
                    </div>
                  )}

                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Segmentation / Predicted Video (Primary)</label>
                      <select
                        value={cmpPredVideo ? `${cmpPredRoot}::${cmpPredVideo}` : ''}
                        onChange={(e) => {
                          const val = e.target.value;
                          if (!val) {
                            setCmpPredVideo('');
                            return;
                          }
                          const sep = val.indexOf('::');
                          if (sep > 0) {
                            setCmpPredRoot(val.slice(0, sep) as 'input' | 'output');
                            setCmpPredVideo(val.slice(sep + 2));
                          } else {
                            setCmpPredRoot('input');
                            setCmpPredVideo(val);
                          }
                        }}
                        className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
                      >
                        <option value="">Select predicted / overlay video...</option>
                        {outputVideos.length > 0 && (
                          <optgroup label="Generated Overlay / Inference Videos (output/)">
                            {outputVideos.map((s) => (
                              <option key={`output::${s.relative_path}`} value={`output::${s.relative_path}`}>
                                output/{s.relative_path}
                              </option>
                            ))}
                          </optgroup>
                        )}
                        <optgroup label="Input Videos (input/)">
                          {sources.map((s) => (
                            <option key={`input::${s.relative_path}`} value={`input::${s.relative_path}`}>
                              input/{s.relative_path}
                            </option>
                          ))}
                        </optgroup>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Raw Unlabeled Video (Reference)</label>
                      <select value={cmpRawVideo} onChange={(e) => setCmpRawVideo(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs">
                        <option value="">Select raw video...</option>
                        {sources.map((s) => <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>)}
                      </select>
                    </div>
                  </div>
                </section>

                {/* Bigger Segmentation Window (8 cols) + Smaller Raw Reference Window (4 cols) */}
                <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                  <div className="grid gap-4 lg:grid-cols-12">
                    <div className="overflow-hidden rounded-xl border border-indigo-200 bg-slate-950 lg:col-span-8">
                      <div className="flex items-center justify-between border-b border-slate-800 px-3 py-1.5 text-[11px] font-semibold text-indigo-300">
                        <span>SEGMENTATION OVERLAY (PRIMARY)</span>
                        <span className="font-mono text-slate-400">Keys: ← Prev · → Next · Space Play · E Extract</span>
                      </div>
                      {cmpPredVideo ? (
                        <video
                          ref={predVideoRef}
                          controls
                          src={`/api/v1/media/preview?root_alias=${cmpPredRoot}&relative_path=${encodeURIComponent(cmpPredVideo)}`}
                          onPlay={() => rawVideoRef.current?.play().catch(() => {})}
                          onPause={() => rawVideoRef.current?.pause()}
                          onSeeked={() => {
                            if (predVideoRef.current && rawVideoRef.current) {
                              rawVideoRef.current.currentTime = predVideoRef.current.currentTime;
                            }
                          }}
                          className="aspect-video w-full"
                        />
                      ) : (
                        <div className="flex aspect-video items-center justify-center text-xs text-slate-500">Select a segmentation video above</div>
                      )}
                    </div>

                    <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-950 lg:col-span-4">
                      <div className="border-b border-slate-800 px-3 py-1.5 text-[11px] font-semibold text-slate-300">RAW UNLABELED (SYNCED)</div>
                      {cmpRawVideo ? (
                        <video
                          ref={rawVideoRef}
                          controls
                          src={`/api/v1/media/preview?root_alias=input&relative_path=${encodeURIComponent(cmpRawVideo)}`}
                          className="aspect-video w-full"
                        />
                      ) : (
                        <div className="flex aspect-video items-center justify-center text-xs text-slate-500">Select a raw video above</div>
                      )}
                    </div>
                  </div>

                  {/* Dual-Folder Extraction Controls */}
                  <div className="mt-4 grid gap-3 rounded-xl bg-slate-50 p-4 ring-1 ring-slate-200/80 sm:grid-cols-6">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Prefix</label>
                      <input type="text" value={cmpPrefix} onChange={(e) => setCmpPrefix(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Raw Output Folder</label>
                      <input type="text" value={cmpFolder} onChange={(e) => setCmpFolder(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Seg Output Folder</label>
                      <input type="text" value={cmpPredOutFolder} onChange={(e) => setCmpPredOutFolder(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Failure Reason</label>
                      <select value={cmpReason} onChange={(e) => setCmpReason(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="missed_object">Missed Object</option>
                        <option value="false_positive">False Positive</option>
                        <option value="bad_boundary">Bad Boundary</option>
                        <option value="wrong_class">Wrong Class</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Format</label>
                      <select value={cmpFormat} onChange={(e) => setCmpFormat(e.target.value as 'jpg' | 'png' | 'webp')} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="jpg">JPG</option><option value="png">PNG</option><option value="webp">WEBP</option>
                      </select>
                    </div>
                    <div className="flex items-end">
                      <button
                        disabled={!cmpRawVideo}
                        onClick={handleExtractSyncedHardFrame}
                        className="w-full rounded-lg bg-rose-600 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                      >
                        Extract Synced (E)
                      </button>
                    </div>
                  </div>

                  {cmpExtracted.length > 0 && (
                    <div className="mt-4 rounded-xl bg-emerald-50 p-3 text-xs text-emerald-900">
                      <div className="mb-1 font-semibold">
                        Saved {cmpExtracted.length} synced pair(s) to <code className="font-mono">output/{cmpFolder}/</code> &amp; <code className="font-mono">output/{cmpPredOutFolder}/</code>:
                      </div>
                      {cmpExtracted.slice(0, 5).map((r) => (
                        <div key={r.output_filename} className="font-mono text-[11px]">
                          • {r.output_filename} @ {r.timestamp_seconds}s ({r.failure_reason})
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              </div>
            )}
              </div>
            )}

            {/* IMAGE STUDIO — VISUAL THUMBNAIL GRID + RIGHT INSPECTOR */}
            {tab === 'image' && (
              <div className="grid gap-6 lg:grid-cols-12">
                <div className="lg:col-span-7">
                  <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-5 py-4">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-900">Visual Asset Grid</h2>
                        <p className="text-xs text-slate-500">
                          Click thumbnails to select ({selectedImages.length} of {imageEntries.length})
                          {imgSourceLabel ? ` · ${imgSourceLabel}` : ''}
                        </p>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <select
                          value={imgRoot}
                          onChange={(e) => {
                            setImgSourceLabel('');
                            setImgRoot(e.target.value as 'output' | 'input');
                          }}
                          className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700"
                        >
                          <option value="output">Root: output</option>
                          <option value="input">Root: input</option>
                        </select>
                        <button
                          type="button"
                          onClick={async () => {
                            setError(null);
                            try {
                              const picked = await api.pickFolder('Select Image Folder');
                              if (!picked.cancelled && picked.path) {
                                const res = await api.images('output', picked.path);
                                setImageEntries(res.items);
                                setSelectedImages(res.items.slice(0, 60).map((i) => i.relative_path));
                                setImgSourceLabel(picked.path);
                              }
                            } catch (e) {
                              setError(e instanceof Error ? e.message : 'Failed to load folder');
                            }
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                        >
                          <FolderOpen className="h-3.5 w-3.5" /> Browse Folder
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            setError(null);
                            try {
                              const picked = await api.pickFile('Select Single Image');
                              if (!picked.cancelled && picked.path) {
                                const res = await api.images('output', picked.path);
                                setImageEntries(res.items);
                                setSelectedImages(res.items.map((i) => i.relative_path));
                                setImgSourceLabel(picked.path);
                              }
                            } catch (e) {
                              setError(e instanceof Error ? e.message : 'Failed to load image');
                            }
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <ImageIcon className="h-3.5 w-3.5" /> Browse Image
                        </button>
                        <button onClick={() => setSelectedImages(imageEntries.slice(0, 60).map((i) => i.relative_path))} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50">
                          All
                        </button>
                        <button onClick={() => setSelectedImages([])} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50">
                          Clear
                        </button>
                      </div>
                    </div>
                    {imageEntries.length === 0 ? (
                      <div className="p-10 text-center text-sm text-slate-500">No images found in <code className="font-mono text-xs">{imgRoot}</code>. Extract frames in Video Studio first.</div>
                    ) : (
                      <div className="grid max-h-[540px] grid-cols-3 gap-3 overflow-y-auto p-5 sm:grid-cols-4">
                        {imageEntries.slice(0, 48).map((img) => {
                          const isSel = selectedImages.includes(img.relative_path);
                          return (
                            <button
                              key={img.relative_path}
                              type="button"
                              onClick={() =>
                                setSelectedImages((prev) =>
                                  prev.includes(img.relative_path) ? prev.filter((p) => p !== img.relative_path) : [...prev, img.relative_path]
                                )
                              }
                              className={`group relative overflow-hidden rounded-xl border text-left transition ${
                                isSel ? 'border-indigo-600 ring-2 ring-indigo-600/20' : 'border-slate-200 hover:border-slate-300'
                              }`}
                            >
                              <img
                                src={`/api/v1/media/preview?root_alias=${imgRoot}&relative_path=${encodeURIComponent(img.relative_path)}`}
                                alt={img.name}
                                loading="lazy"
                                className="aspect-video w-full bg-slate-100 object-cover"
                              />
                              <div className="truncate bg-white px-2 py-1.5 text-[11px] font-medium text-slate-700">{img.name}</div>
                              {isSel && (
                                <span className="absolute top-2 right-2 flex h-5 w-5 items-center justify-center rounded-full bg-indigo-600 text-white shadow">
                                  <Check className="h-3 w-3" />
                                </span>
                              )}
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </section>
                </div>

                <div className="lg:col-span-5">
                  <section className="sticky top-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-4 text-sm font-semibold text-slate-900">Transform Inspector</h2>
                    {presets.filter((p) => p.operation === 'image.transform').length > 0 && (
                      <div className="mb-4 flex flex-wrap gap-1.5">
                        {presets.filter((p) => p.operation === 'image.transform').map((p) => (
                          <button key={p.id} onClick={() => applyPreset(p)} className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-indigo-400 hover:text-indigo-700">
                            {p.name}
                          </button>
                        ))}
                      </div>
                    )}
                    <div className="space-y-4">
                      <div>
                        <label className="mb-1.5 block text-xs font-semibold text-slate-700">Resize Mode</label>
                        <select value={imgResizeMode} onChange={(e) => setImgResizeMode(e.target.value as 'none' | 'exact' | 'fit' | 'letterbox')} className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm">
                          <option value="none">Keep Original Size</option>
                          <option value="letterbox">Letterbox (Pad to Target)</option>
                          <option value="fit">Fit (Preserve Aspect)</option>
                          <option value="exact">Exact Dimensions</option>
                        </select>
                      </div>
                      <div className="grid grid-cols-2 gap-3">
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Width (px)</label>
                          <input type="number" disabled={imgResizeMode === 'none'} value={imgWidth} onChange={(e) => setImgWidth(Number(e.target.value))} className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm disabled:bg-slate-100" />
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Height (px)</label>
                          <input type="number" disabled={imgResizeMode === 'none'} value={imgHeight} onChange={(e) => setImgHeight(Number(e.target.value))} className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm disabled:bg-slate-100" />
                        </div>
                      </div>
                      <div className="grid grid-cols-3 gap-2">
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Rotate</label>
                          <select value={imgRotate} onChange={(e) => setImgRotate(Number(e.target.value) as 0 | 90 | 180 | 270)} className="w-full rounded-xl border border-slate-300 bg-white px-2.5 py-2 text-sm">
                            <option value={0}>0°</option><option value={90}>90°</option><option value={180}>180°</option><option value={270}>270°</option>
                          </select>
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Color</label>
                          <select value={imgColor} onChange={(e) => setImgColor(e.target.value as 'keep' | 'rgb' | 'grayscale')} className="w-full rounded-xl border border-slate-300 bg-white px-2.5 py-2 text-sm">
                            <option value="keep">Keep</option><option value="rgb">RGB</option><option value="grayscale">Gray</option>
                          </select>
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Format</label>
                          <select value={imgFormat} onChange={(e) => setImgFormat(e.target.value as 'jpg' | 'png' | 'webp')} className="w-full rounded-xl border border-slate-300 bg-white px-2.5 py-2 text-sm">
                            <option value="jpg">JPG</option><option value="png">PNG</option><option value="webp">WEBP</option>
                          </select>
                        </div>
                      </div>
                      <div className="flex gap-5 text-xs font-medium text-slate-700">
                        <label className="flex items-center gap-2"><input type="checkbox" checked={imgFlipH} onChange={(e) => setImgFlipH(e.target.checked)} className="rounded" /> Flip Horizontal</label>
                        <label className="flex items-center gap-2"><input type="checkbox" checked={imgFlipV} onChange={(e) => setImgFlipV(e.target.checked)} className="rounded" /> Flip Vertical</label>
                      </div>
                      <div>
                        <label className="mb-1 block text-xs font-semibold text-slate-700">Output Directory</label>
                        <FolderPickerInput value={imgOutputDir} onChange={setImgOutputDir} placeholder="image_studio_run_01" title="Select Image Studio Output Folder" />
                      </div>
                      <button
                        onClick={handleSubmitImage}
                        disabled={submitting || selectedImages.length === 0}
                        className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-50"
                      >
                        <Play className="h-4 w-4" /> Transform {selectedImages.length} Image{selectedImages.length === 1 ? '' : 's'}
                      </button>

                      {/* V2 Tiling & Seeded Augmentation Quick Actions */}
                      <div className="border-t border-slate-100 pt-4">
                        <div className="mb-2 text-xs font-semibold text-slate-700">Tiling &amp; Seeded Augmentation (First Selected)</div>
                        <div className="grid grid-cols-2 gap-2">
                          <button
                            type="button"
                            disabled={selectedImages.length === 0}
                            onClick={async () => {
                              setError(null);
                              try {
                                const r = await api.tileImage({ input_root_alias: imgRoot, relative_path: selectedImages[0], output_relative_dir: 'tiled_output', tile_size: 256, overlap: 32 });
                                setTileAugMsg(`Created ${r.tile_count} tiles in output/tiled_output/`);
                              } catch (e) { setError(e instanceof Error ? e.message : 'Tiling failed'); }
                            }}
                            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                          >
                            Tile (256px)
                          </button>
                          <button
                            type="button"
                            disabled={selectedImages.length === 0}
                            onClick={async () => {
                              setError(null);
                              try {
                                const r = await api.augmentImage({ input_root_alias: imgRoot, relative_path: selectedImages[0], output_relative_dir: 'augmented_output', seed: 42, copies: 3 });
                                setTileAugMsg(`Generated ${r.count} seeded augmentations in output/augmented_output/`);
                              } catch (e) { setError(e instanceof Error ? e.message : 'Augmentation failed'); }
                            }}
                            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                          >
                            Augment (3x)
                          </button>
                        </div>
                        {tileAugMsg && <div className="mt-2 text-xs font-medium text-emerald-700">{tileAugMsg}</div>}
                      </div>
                    </div>
                  </section>
                </div>
              </div>
            )}

            {/* DATASET & QC */}
            {tab === 'dataset' && (
              <div className="space-y-6">
                {/* Data Folder Selector */}
                <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                  <div className="flex flex-wrap items-end gap-3">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Source Root</label>
                      <select value={imgRoot} onChange={(e) => setImgRoot(e.target.value as 'output' | 'input')} className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium">
                        <option value="output">output</option>
                        <option value="input">input</option>
                      </select>
                    </div>
                    <div className="flex-1 min-w-[200px]">
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Dataset Folder Path (under {imgRoot}/)</label>
                      <input type="text" value={dsSubdir} onChange={(e) => setDsSubdir(e.target.value)} placeholder="Leave empty for all, or e.g. dataset_run_01" className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs" />
                    </div>
                    <button
                      onClick={async () => {
                        setError(null);
                        try {
                          const res = await fetch(`/api/v1/images?root_alias=${imgRoot}&relative_dir=${encodeURIComponent(dsSubdir.trim())}`).then((r) => r.json());
                          setImageEntries(res.items || []);
                          setSelectedImages((res.items || []).map((i: MediaEntry) => i.relative_path));
                        } catch (e) { setError(e instanceof Error ? e.message : 'Scan failed'); }
                      }}
                      className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                    >
                      Load Folder ({selectedImages.length} images)
                    </button>
                  </div>
                </section>

                <div className="grid gap-6 sm:grid-cols-2">
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="text-sm font-semibold text-slate-900">1. Dataset Split Configuration</h2>
                    <p className="mt-1 mb-4 text-xs text-slate-500">Customize train/val/test ratios, seed, and source-group isolation.</p>
                    <div className="grid grid-cols-3 gap-2 mb-3">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Train Ratio</label>
                        <input type="number" step="0.05" min="0" max="1" value={splitTrain} onChange={(e) => setSplitTrain(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Val Ratio</label>
                        <input type="number" step="0.05" min="0" max="1" value={splitVal} onChange={(e) => setSplitVal(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Test Ratio</label>
                        <input type="number" step="0.05" min="0" max="1" value={splitTest} onChange={(e) => setSplitTest(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-2 mb-3">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Random Seed</label>
                        <input type="number" value={splitSeed} onChange={(e) => setSplitSeed(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                      <label className="flex items-end gap-2 pb-1.5 text-xs font-medium text-slate-700">
                        <input type="checkbox" checked={splitGroupBySource} onChange={(e) => setSplitGroupBySource(e.target.checked)} className="rounded" />
                        Group by Source Video
                      </label>
                    </div>
                    <div className="flex gap-2">
                      <FolderPickerInput value={splitOutDir} onChange={setSplitOutDir} placeholder="dataset_split_01" title="Select Dataset Split Output Folder" />
                      <button
                        disabled={selectedImages.length === 0}
                        onClick={async () => {
                          setError(null);
                          try {
                            setSplitResult(await api.datasetSplit({ input_root_alias: imgRoot, output_root_alias: 'output', output_relative_dir: splitOutDir, relative_paths: selectedImages, train_ratio: splitTrain, val_ratio: splitVal, test_ratio: splitTest, seed: splitSeed, group_by_source: splitGroupBySource }));
                          } catch (e) { setError(e instanceof Error ? e.message : 'Split failed'); }
                        }}
                        className="shrink-0 rounded-xl bg-indigo-600 px-5 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        Generate Split
                      </button>
                    </div>
                    {splitResult && (
                      <div className="mt-4 grid grid-cols-3 gap-2">
                        {(['train', 'val', 'test'] as const).map((k) => (
                          <div key={k} className="rounded-xl bg-emerald-50 p-3 text-center ring-1 ring-emerald-200">
                            <div className="text-[11px] font-semibold text-emerald-700 uppercase">{k}</div>
                            <div className="text-lg font-bold text-emerald-900 tabular-nums">{splitResult.counts[k]}</div>
                          </div>
                        ))}
                      </div>
                    )}
                  </section>

                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="text-sm font-semibold text-slate-900">2. Dataset Quality Control (QC)</h2>
                    <p className="mt-1 mb-4 text-xs text-slate-500">Configure sharpness threshold and report output directory.</p>
                    <div className="grid grid-cols-2 gap-3 mb-4">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Blur / Sharpness Threshold</label>
                        <input type="number" step="1" min="0" value={qcBlurThreshold} onChange={(e) => setQcBlurThreshold(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Save Report Folder (output/)</label>
                        <input type="text" value={qcReportDir} onChange={(e) => setQcReportDir(e.target.value)} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs" />
                      </div>
                    </div>
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        try {
                          setQcResult(await api.datasetQC({ input_root_alias: imgRoot, relative_paths: selectedImages, blur_threshold: qcBlurThreshold, save_report_dir: qcReportDir.trim() || 'qc_report_latest' }));
                        } catch (e) { setError(e instanceof Error ? e.message : 'QC failed'); }
                      }}
                      className="rounded-xl bg-slate-900 px-5 py-2.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
                    >
                      Run Full QC Scan ({selectedImages.length} images)
                    </button>
                    {qcResult && (
                      <div className="mt-4 grid grid-cols-4 gap-2">
                        {[
                          ['OK', qcResult.summary.ok_count, 'bg-emerald-50 text-emerald-900'],
                          ['Dupes', qcResult.summary.duplicate_count, 'bg-amber-50 text-amber-900'],
                          ['Blurry', qcResult.summary.blurry_count, 'bg-orange-50 text-orange-900'],
                          ['Corrupt', qcResult.summary.corrupt_count, 'bg-rose-50 text-rose-900'],
                        ].map(([label, val, cls]) => (
                          <div key={label as string} className={`rounded-xl p-3 text-center ${cls}`}>
                            <div className="text-[11px] font-semibold uppercase">{label}</div>
                            <div className="text-lg font-bold tabular-nums">{val}</div>
                          </div>
                        ))}
                      </div>
                    )}
                  </section>
                </div>

                {/* V2 Dataset Doctor, Visual Similarity Search & SQL Metadata Sink */}
                <div className="grid gap-6 sm:grid-cols-3">
                  <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                    <h2 className="text-sm font-semibold text-slate-900">3. Dataset Doctor</h2>
                    <p className="mt-1 mb-3 text-xs text-slate-500">Diagnose duplicates, blur, corrupt files, and resolution stats.</p>
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        try {
                          setDoctorResult(await api.datasetDoctor({ input_root_alias: imgRoot, relative_paths: selectedImages, blur_threshold: qcBlurThreshold }));
                        } catch (e) { setError(e instanceof Error ? e.message : 'Doctor failed'); }
                      }}
                      className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                    >
                      Run Dataset Doctor
                    </button>
                    {doctorResult && (
                      <div className="mt-3 space-y-1.5 text-xs">
                        <div className="font-semibold text-slate-800">Findings: {doctorResult.diagnostics_count}</div>
                        {doctorResult.diagnostics.map((d) => (
                          <div key={d.code} className="rounded-lg bg-amber-50 p-2 text-[11px] text-amber-900">
                            <strong>{d.code}</strong> ({d.count}): {d.remediation}
                          </div>
                        ))}
                      </div>
                    )}
                  </section>

                  <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                    <h2 className="text-sm font-semibold text-slate-900">4. Visual Similarity Search</h2>
                    <p className="mt-1 mb-3 text-xs text-slate-500">Find top-5 images visually similar to the first image in the loaded folder.</p>
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        try {
                          const r = await api.searchSimilar({ input_root_alias: imgRoot, index_paths: selectedImages, query_relative_path: selectedImages[0], top_k: 5 });
                          setSearchMatches(r.matches);
                        } catch (e) { setError(e instanceof Error ? e.message : 'Search failed'); }
                      }}
                      className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
                    >
                      Find Similar Images
                    </button>
                    {searchMatches.length > 0 && (
                      <div className="mt-3 space-y-1 font-mono text-[11px] text-slate-700">
                        {searchMatches.map((m) => (
                          <div key={m.relative_path} className="flex justify-between">
                            <span className="truncate">{m.relative_path.split('/').pop()}</span>
                            <span className="font-bold text-indigo-700">{m.score}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </section>

                  <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                    <h2 className="text-sm font-semibold text-slate-900">5. SQL Metadata Export</h2>
                    <p className="mt-1 mb-3 text-xs text-slate-500">Export frame records to portable <code className="font-mono">metadata.sqlite</code> or external SQL URL.</p>
                    <input
                      type="text"
                      value={sqlConnUrl}
                      onChange={(e) => setSqlConnUrl(e.target.value)}
                      placeholder="Optional SQL URL (blank = local .sqlite)"
                      className="mb-2 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-[11px]"
                    />
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        try {
                          const r = await api.sqlExport({
                            run_name: dsSubdir || 'dataset_export',
                            output_relative_dir: 'sql_exports',
                            connection_url: sqlConnUrl.trim() || null,
                            frame_records: selectedImages.map((p, idx) => ({ source_relative_path: p, output_filename: p.split('/').pop(), sequence_index: idx })),
                          });
                          setSqlExportMsg(`Exported ${r.written.frame_records} rows to ${r.target}`);
                        } catch (e) { setError(e instanceof Error ? e.message : 'SQL export failed'); }
                      }}
                      className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                    >
                      Export to SQL
                    </button>
                    {sqlExportMsg && <div className="mt-2 break-all text-[11px] font-medium text-emerald-800">{sqlExportMsg}</div>}
                  </section>
                </div>
              </div>
            )}

            {/* PIPELINES & FILE MANAGER */}
            {tab === 'pipelines' && (
              <div className="space-y-6">
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <h2 className="text-sm font-semibold text-slate-900">Configurable Sequential Pipeline Runner</h2>
                  <p className="mt-1 mb-4 text-xs text-slate-500">Choose your input video path, toggle stages on/off, and customize every parameter.</p>

                  <div className="mb-3 inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
                    <button type="button" onClick={() => setPipeInputMode('single')} className={`rounded-md px-3 py-1 font-semibold ${pipeInputMode === 'single' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600'}`}>
                      Single Video
                    </button>
                    <button type="button" onClick={() => setPipeInputMode('folder')} className={`rounded-md px-3 py-1 font-semibold ${pipeInputMode === 'folder' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600'}`}>
                      Entire Folder of Videos
                    </button>
                  </div>

                  <div className="grid gap-4 sm:grid-cols-3 mb-4">
                    <div>
                      {pipeInputMode === 'single' ? (
                        <>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Input Video Path (under input/)</label>
                          <input type="text" value={pipeVideoPath || selected[0] || ''} onChange={(e) => setPipeVideoPath(e.target.value)} placeholder="e.g. sample_10s_30fps.mp4" className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs" />
                        </>
                      ) : (
                        <>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Input Videos Folder (under input/)</label>
                          <input type="text" value={pipeFolderPath} onChange={(e) => setPipeFolderPath(e.target.value)} placeholder="Leave empty for all, or e.g. uploads" className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs" />
                        </>
                      )}
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Extract Every Nth Frame</label>
                      <input type="number" min="1" value={pipeEveryNth} onChange={(e) => setPipeEveryNth(Math.max(1, Number(e.target.value)))} className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs tabular-nums" />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Output Folder (under output/)</label>
                      <FolderPickerInput value={pipeOutDir} onChange={setPipeOutDir} placeholder="pipeline_run_01" title="Select Pipeline Output Folder" />
                    </div>
                  </div>

                  {/* Stage Toggles & Parameters */}
                  <div className="grid gap-3 sm:grid-cols-3 mb-5">
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                      <label className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-900">
                        <input type="checkbox" checked={pipeEnableTransform} onChange={(e) => setPipeEnableTransform(e.target.checked)} className="rounded" />
                        Stage 2: Resize / Crop Transform
                      </label>
                      {pipeEnableTransform && (
                        <div className="space-y-2">
                          <select value={pipeResizeMode} onChange={(e) => setPipeResizeMode(e.target.value as 'letterbox' | 'fit' | 'exact')} className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs">
                            <option value="letterbox">Letterbox</option>
                            <option value="fit">Fit (Keep Aspect)</option>
                            <option value="exact">Exact</option>
                          </select>
                          <div className="grid grid-cols-2 gap-2">
                            <input type="number" value={pipeWidth} onChange={(e) => setPipeWidth(Number(e.target.value))} placeholder="Width" className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs" />
                            <input type="number" value={pipeHeight} onChange={(e) => setPipeHeight(Number(e.target.value))} placeholder="Height" className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs" />
                          </div>
                        </div>
                      )}
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                      <label className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-900">
                        <input type="checkbox" checked={pipeEnableQC} onChange={(e) => setPipeEnableQC(e.target.checked)} className="rounded" />
                        Stage 3: Dataset QC
                      </label>
                      {pipeEnableQC && (
                        <div>
                          <label className="mb-1 block text-[11px] text-slate-600">Blur Threshold</label>
                          <input type="number" value={pipeBlurThreshold} onChange={(e) => setPipeBlurThreshold(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs" />
                        </div>
                      )}
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                      <label className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-900">
                        <input type="checkbox" checked={pipeEnableSplit} onChange={(e) => setPipeEnableSplit(e.target.checked)} className="rounded" />
                        Stage 4: Train / Val / Test Split
                      </label>
                      {pipeEnableSplit && (
                        <div className="grid grid-cols-3 gap-1.5">
                          <input type="number" step="0.05" value={pipeTrain} onChange={(e) => setPipeTrain(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-1.5 py-1 text-xs" title="Train" />
                          <input type="number" step="0.05" value={pipeVal} onChange={(e) => setPipeVal(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-1.5 py-1 text-xs" title="Val" />
                          <input type="number" step="0.05" value={pipeTest} onChange={(e) => setPipeTest(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-1.5 py-1 text-xs" title="Test" />
                        </div>
                      )}
                    </div>
                  </div>

                  <button
                    disabled={pipeRunning || (pipeInputMode === 'single' && !(pipeVideoPath || selected[0]))}
                    onClick={async () => {
                      setPipeRunning(true);
                      setError(null);
                      const stages: { operation: string; params: Record<string, unknown> }[] = [
                        { operation: 'video.extract', params: { mode: 'every_nth', every_nth: pipeEveryNth } },
                      ];
                      if (pipeEnableTransform) {
                        stages.push({ operation: 'image.transform', params: { resize_mode: pipeResizeMode, width: pipeWidth, height: pipeHeight } });
                      }
                      if (pipeEnableQC) {
                        stages.push({ operation: 'dataset.qc', params: { blur_threshold: pipeBlurThreshold } });
                      }
                      if (pipeEnableSplit) {
                        stages.push({ operation: 'dataset.split', params: { train_ratio: pipeTrain, val_ratio: pipeVal, test_ratio: pipeTest } });
                      }
                      try {
                        const body: Record<string, unknown> = {
                          name: 'custom_pipeline',
                          input_root_alias: 'input',
                          output_root_alias: 'output',
                          output_relative_dir: pipeOutDir.trim() || 'pipeline_run_01',
                          stages,
                        };
                        if (pipeInputMode === 'folder') {
                          body.source_folder = pipeFolderPath.trim();
                        } else {
                          body.source_video_path = (pipeVideoPath || selected[0]).trim();
                        }
                        setPipeResult(await api.runPipeline(body));
                      } catch (e) { setError(e instanceof Error ? e.message : 'Pipeline failed'); } finally { setPipeRunning(false); }
                    }}
                    className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    <Play className="h-4 w-4" /> {pipeRunning ? 'Running Pipeline...' : pipeInputMode === 'folder' ? 'Run Pipeline on All Videos in Folder' : 'Run Configured Pipeline'}
                  </button>
                  {pipeResult && (
                    <div className="mt-5 grid gap-3 sm:grid-cols-4">
                      {pipeResult.stages.map((s) => (
                        <div key={s.stage_index} className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5">
                          <div className="text-xs font-bold text-emerald-900">{s.stage_index + 1}. {s.operation}</div>
                          <div className="mt-1 text-xs text-emerald-700 tabular-nums">{s.elapsed_seconds}s · {s.status}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>

                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <h2 className="text-sm font-semibold text-slate-900">Safe Batch File Manager (Dry-Run First)</h2>
                  <p className="mt-1 mb-4 text-xs text-slate-500">Preview collision-checked renames before executing two-phase atomic moves.</p>
                  <div className="flex flex-wrap items-center gap-3">
                    <input type="text" value={renamePrefix} onChange={(e) => setRenamePrefix(e.target.value)} className="rounded-xl border border-slate-300 px-3 py-2 text-sm" />
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setRenameDone(null);
                        try { setRenamePlan(await api.previewRename({ root_alias: 'output', relative_paths: selectedImages.slice(0, 20), prefix: renamePrefix, sequential: true, zero_pad: 4, start_index: 1 })); }
                        catch (e) { setError(e instanceof Error ? e.message : 'Preview failed'); }
                      }}
                      className="rounded-xl border border-slate-300 px-4 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50"
                    >
                      Preview Dry-Run Plan
                    </button>
                    {renamePlan && !renamePlan.has_collisions && (
                      <button
                        onClick={async () => {
                          const res = await api.executeRename({ root_alias: 'output', relative_paths: selectedImages.slice(0, 20), prefix: renamePrefix, sequential: true, zero_pad: 4, start_index: 1 });
                          setRenameDone(`Renamed ${res.renamed} files safely.`);
                          setRenamePlan(null);
                        }}
                        className="rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                      >
                        Execute Approved Plan
                      </button>
                    )}
                  </div>
                  {renameDone && <div className="mt-3 text-xs font-medium text-emerald-700">{renameDone}</div>}
                  {renamePlan && (
                    <div className="mt-4 max-h-48 overflow-y-auto rounded-xl bg-slate-50 p-3 font-mono text-xs ring-1 ring-slate-200">
                      {renamePlan.operations.slice(0, 8).map((op) => (
                        <div key={op.source_relative} className="flex items-center justify-between py-1">
                          <span className="truncate text-slate-500">{op.source_relative}</span>
                          <span className="mx-2 text-slate-300">→</span>
                          <span className="font-semibold text-slate-900">{op.target_relative}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              </div>
            )}

            {/* SEGMENTATION */}
            {tab === 'segmentation' && (
              <div className="space-y-6">
                <div className="grid gap-4 sm:grid-cols-3">
                  {models.map((m) => (
                    <div key={m.model_id} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-sm font-bold text-slate-900">{m.display_name}</span>
                        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${m.available ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
                          {m.available ? 'Ready' : 'GPU Extra'}
                        </span>
                      </div>
                      <div className="mb-2 text-xs text-slate-600">Modes: {m.supported_modes.join(', ')}</div>
                      {m.unavailable_reason && <p className="text-xs text-slate-500">{m.unavailable_reason}</p>}
                    </div>
                  ))}
                </div>
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Automatic SAM 2 Segmentation &amp; Polygon Control</h2>
                      <p className="text-xs text-slate-500">
                        Run SAM 2 on <strong>{selectedImages.length}</strong> selected images from <code className="font-mono">{imgRoot}/</code> and export simplified Label Studio polygon labels. Place or upload SAM 2 weights into <code className="font-mono">./models/</code>.
                      </p>
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                      {infUploadingModel ? 'Uploading SAM 2 Weight...' : 'Upload SAM 2 Weight (./models/)'}
                      <input
                        type="file"
                        accept=".pt,.pth,.safetensors,.onnx"
                        className="hidden"
                        onChange={async (e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          setInfUploadingModel(true);
                          setError(null);
                          try {
                            await api.uploadInferenceModel(file);
                            api.models().then((m) => setModels(m.models)).catch(() => {});
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfUploadingModel(false);
                            e.target.value = '';
                          }
                        }}
                      />
                    </label>
                  </div>
                  {/* Video Source Picker & Quick Upload inside Segmentation */}
                  <div className="mb-4 grid gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 sm:grid-cols-4">
                    <div className="sm:col-span-2">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Select Video (from Video Studio / input/)</label>
                      <select
                        value={samVideoPath || (sources[0]?.relative_path ?? '')}
                        onChange={(e) => setSamVideoPath(e.target.value)}
                        className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                      >
                        {sources.length === 0 && <option value="">No videos uploaded yet</option>}
                        {sources.map((s) => (
                          <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Sample Every Nth Frame</label>
                      <input
                        type="number"
                        min={1}
                        value={samVideoEveryNth}
                        onChange={(e) => setSamVideoEveryNth(Math.max(1, Number(e.target.value)))}
                        className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs tabular-nums"
                      />
                    </div>
                    <div className="flex items-end gap-2">
                      <label className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100">
                        {uploadingVideo ? 'Uploading...' : 'Upload Video'}
                        <input
                          type="file"
                          accept="video/*"
                          className="hidden"
                          onChange={async (e) => {
                            const file = e.target.files?.[0];
                            if (!file) return;
                            setUploadingVideo(true);
                            setError(null);
                            try {
                              const up = await api.uploadVideo(file);
                              const list = await api.sources(sourceSubdir);
                              setSources(list.items);
                              setSamVideoPath(up.relative_path);
                            } catch (err) {
                              setError(String(err));
                            } finally {
                              setUploadingVideo(false);
                              e.target.value = '';
                            }
                          }}
                        />
                      </label>
                      <button
                        disabled={samExtractingVideo || !(samVideoPath || sources[0]?.relative_path)}
                        onClick={() => {
                          const targetVid = samVideoPath || sources[0]?.relative_path;
                          if (targetVid) extractAndSelectFrames(targetVid, 'sam2_frames', 'sam');
                        }}
                        className="flex-1 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {samExtractingVideo ? 'Extracting...' : 'Load Frames'}
                      </button>
                    </div>
                  </div>

                  <div className="grid gap-3 sm:grid-cols-5 mb-4">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Segmentation Model</label>
                      <select value={samModelChoice} onChange={(e) => setSamModelChoice(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="sam2-hiera-large">SAM 2 (Hiera Large · Default)</option>
                        <option value="sam3-text">SAM 3 (Text / Exemplar)</option>
                        <option value="dinov2-sam2">DINOv2 + SAM 2 (Few-Shot)</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Class Label</label>
                      <input type="text" value={samLabel} onChange={(e) => setSamLabel(e.target.value)} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Max Polygons / Image</label>
                      <input type="number" min={1} max={200} value={samMaxPolygons} onChange={(e) => setSamMaxPolygons(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Max Points / Polygon</label>
                      <input type="number" min={3} max={256} value={samMaxPoints} onChange={(e) => setSamMaxPoints(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Folder (output/)</label>
                      <FolderPickerInput value={samOutDir} onChange={setSamOutDir} placeholder="sam2_polygons" title="Select Auto Segment Output Folder" />
                    </div>
                  </div>
                  <label className="mb-3 inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                    <input
                      type="checkbox"
                      checked={samSaveFrames}
                      onChange={(e) => setSamSaveFrames(e.target.checked)}
                      className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                    />
                    Also save individual overlay frames (unchecked = save overlay video only)
                  </label>
                  <div className="flex flex-wrap items-center gap-3 mb-4">
                    <button
                      disabled={samRunning || selectedImages.length === 0}
                      onClick={async () => {
                        setSamRunning(true);
                        setSamStatus(null);
                        setSamVideoRel(null);
                        setError(null);
                        try {
                          const res = await api.runSam2Predict({
                            model_id: samModelChoice,
                            input_root_alias: imgRoot,
                            relative_paths: selectedImages.slice(0, 10),
                            output_relative_dir: samOutDir.trim() || 'sam2_polygons',
                            label: samLabel.trim() || 'Object',
                            max_polygons: samMaxPolygons,
                            max_points_per_polygon: samMaxPoints,
                            save_frames: samSaveFrames,
                          });
                          setSamOverlays(res.overlay_relative_paths || []);
                          setSamVideoRel(res.overlay_video_relative_path || null);
                          setLsExportPreview(JSON.stringify(res.label_studio_json, null, 2));
                          const vidNote = res.overlay_video_file ? ` · Saved overlay video: ${res.overlay_video_file}` : '';
                          setSamStatus(`Finished — segmented ${res.images_processed} image(s)${samSaveFrames ? ' + saved frames' : ''}${vidNote}`);
                        } catch (e) {
                          setError(e instanceof Error ? e.message : 'SAM 2 prediction failed');
                        } finally {
                          setSamRunning(false);
                        }
                      }}
                      className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                    >
                      {samRunning ? 'Running SAM 2...' : 'Run Automatic SAM 2 Segmentation'}
                    </button>
                    <button
                      onClick={async () => {
                        setError(null);
                        try {
                          let res = await api.exportLabelStudio({
                            model_version: 'sam2-hiera-large',
                            output_relative_dir: samOutDir.trim() || 'sam2_polygons',
                          });
                          if (!res.label_studio_json || (Array.isArray(res.label_studio_json) && res.label_studio_json.length === 0)) {
                            res = await api.exportLabelStudio({
                              model_version: 'sam2-hiera-large',
                              tasks: [{ image_url: '/data/local-files/?d=output/sample.jpg', original_width: 640, original_height: 360, predictions: [{ label: samLabel || 'Object', points_xy: [[64, 36], [320, 36], [320, 180], [64, 180]], score: 0.94 }] }],
                            });
                          }
                          const text = JSON.stringify(res.label_studio_json, null, 2);
                          setLsExportPreview(text);
                          const blob = new Blob([text], { type: 'application/json' });
                          const url = URL.createObjectURL(blob);
                          const a = document.createElement('a');
                          a.href = url;
                          a.download = 'sam2_polygon_labels.json';
                          a.click();
                          URL.revokeObjectURL(url);
                        } catch (err) {
                          setError(String(err));
                        }
                      }}
                      className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                    >
                      Export Polygon Labels (.json)
                    </button>
                  </div>
                  {samStatus && (
                    <div className="mb-4 flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>{samStatus}</span>
                    </div>
                  )}
                  {samVideoRel && (
                    <div className="mb-4">
                      <div className="mb-1.5 text-xs font-semibold text-slate-700">Saved Segmentation Overlay Video</div>
                      <video
                        controls
                        className="max-h-72 w-full rounded-xl border border-slate-200 bg-black"
                        src={`/api/v1/media/preview?root_alias=output&relative_path=${encodeURIComponent(samVideoRel)}`}
                      />
                    </div>
                  )}
                  {samOverlays.length > 0 && (
                    <div className="mb-4">
                      <div className="mb-2 text-xs font-semibold text-slate-700">Saved Segmented Overlay Frames ({samOverlays.length})</div>
                      <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-4">
                        {samOverlays.map((ov) => (
                          <div key={ov} className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                            <img
                              src={`/api/v1/media/preview?root_alias=output&relative_path=${encodeURIComponent(ov)}`}
                              alt={ov}
                              className="aspect-video w-full object-cover"
                            />
                            <div className="truncate px-2 py-1 font-mono text-[10px] text-slate-600">{ov}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                  {lsExportPreview && <pre className="max-h-72 overflow-auto rounded-xl bg-slate-950 p-4 text-xs text-emerald-300">{lsExportPreview}</pre>}
                </section>
              </div>
            )}

            {/* LIVE VIDEO INFERENCE & MLFLOW-STYLE METRICS STUDIO (VO-049) */}
            {tab === 'live_inference' && (
              <div className="space-y-6">
                {/* Launcher Card */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Run Video Inference Session</h2>
                      <p className="text-xs text-slate-500">
                        Upload or select any vision model (`.onnx`, `.pt`, `.pth`, `.jit`, `.torchscript`, `.safetensors`, `.tflite`, `.gguf`, `.engine`, `.bin`) across Detection, Segmentation, OCR, VLM, Classification, or Depth.
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                        {infUploadingModel ? 'Uploading Model...' : 'Upload Model Weight'}
                        <input
                          type="file"
                          accept=".onnx,.pt,.pth,.safetensors,.torchscript,.jit,.engine,.plan,.tflite,.mlpackage,.mlmodel,.gguf,.bin,.h5,.pb"
                          className="hidden"
                          onChange={async (e) => {
                            const file = e.target.files?.[0];
                            if (!file) return;
                            setInfUploadingModel(true);
                            setError(null);
                            try {
                              const uploaded = await api.uploadInferenceModel(file);
                              const list = await api.inferenceModels();
                              setInfModels(list.models);
                              setInfSelectedModel(uploaded.name);
                            } catch (err) {
                              setError(String(err));
                            } finally {
                              setInfUploadingModel(false);
                              e.target.value = '';
                            }
                          }}
                        />
                      </label>
                      <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50">
                        {infUploadingConfig ? 'Uploading Config...' : 'Upload Config (YAML/JSON)'}
                        <input
                          type="file"
                          accept=".yaml,.yml,.json,.toml,.cfg,.ini"
                          className="hidden"
                          onChange={async (e) => {
                            const file = e.target.files?.[0];
                            if (!file) return;
                            setInfUploadingConfig(true);
                            setError(null);
                            try {
                              const uploaded = await api.uploadInferenceConfig(file);
                              const list = await api.inferenceModels();
                              setInfModels(list.models);
                              setInfConfigs(list.configs || []);
                              setInfSelectedConfig(uploaded.name);
                            } catch (err) {
                              setError(String(err));
                            } finally {
                              setInfUploadingConfig(false);
                              e.target.value = '';
                            }
                          }}
                        />
                      </label>
                      <button
                        onClick={() => {
                          api.inferenceModels().then((r) => {
                            setInfModels(r.models);
                            setInfConfigs(r.configs || []);
                          }).catch(() => {});
                          api.inferenceRuns().then((r) => setInfRuns(r.runs)).catch(() => {});
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                      >
                        <RefreshCw className="h-3.5 w-3.5" /> Refresh
                      </button>
                    </div>
                  </div>

                  <div className="grid gap-4 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Model Weight (./models/)</label>
                      <select
                        value={infSelectedModel}
                        onChange={(e) => setInfSelectedModel(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      >
                        <option value="builtin_telemetry_probe">builtin_telemetry_probe (Built-in Telemetry)</option>
                        {infModels
                          .filter((m) => {
                            const n = m.name.toLowerCase();
                            if (infModelTask === 'depth') return /depth|dpt|midas/.test(n);
                            if (infModelTask === 'segmentation') return /seg|sam|mask/.test(n) && !/depth/.test(n);
                            if (infModelTask === 'detection') return !/depth|dpt|midas|ocr|vlm|clip/.test(n) && !/-seg\./.test(n) && n !== 'model.safetensors';
                            if (infModelTask === 'ocr') return /ocr|trocr|paddle|text|easyocr/.test(n);
                            if (infModelTask === 'vlm') return /vlm|vl|qwen|llava|florence|gguf/.test(n);
                            return !/depth|dpt|midas/.test(n);
                          })
                          .map((m) => (
                            <option key={m.name} value={m.name}>
                              {m.name} ({m.size_mb} MB · {m.format})
                            </option>
                          ))}
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Model Type / Task</label>
                      <select
                        value={infModelTask}
                        onChange={(e) => setInfModelTask(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      >
                        <option value="detection">Object Detection</option>
                        <option value="segmentation">Segmentation</option>
                        <option value="classification">Classification</option>
                        <option value="ocr">OCR (Text Recognition)</option>
                        <option value="vlm">Vision-Language Model (VLM)</option>
                        <option value="depth">Depth Estimation</option>
                        <option value="custom">Custom Vision Model</option>
                      </select>
                    </div>

                    <div>
                      <div className="mb-1 flex items-center justify-between">
                        <label className="text-xs font-semibold text-slate-700">Input Source</label>
                        <div className="flex gap-1 text-[10px]">
                          <button
                            type="button"
                            onClick={() => setInfInputMode('single')}
                            className={`rounded px-1.5 py-0.5 font-semibold ${infInputMode === 'single' ? 'bg-indigo-600 text-white' : 'bg-slate-100 text-slate-600'}`}
                          >
                            Video
                          </button>
                          <button
                            type="button"
                            onClick={() => setInfInputMode('folder')}
                            className={`rounded px-1.5 py-0.5 font-semibold ${infInputMode === 'folder' ? 'bg-indigo-600 text-white' : 'bg-slate-100 text-slate-600'}`}
                          >
                            Folder
                          </button>
                        </div>
                      </div>
                      {infInputMode === 'single' ? (
                        <select
                          value={infSelectedVideo}
                          onChange={(e) => setInfSelectedVideo(e.target.value)}
                          className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                        >
                          {sources.length === 0 && <option value="">No videos in input/</option>}
                          {sources.map((s) => (
                            <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>
                          ))}
                        </select>
                      ) : (
                        <input
                          value={infVideoFolder}
                          onChange={(e) => setInfVideoFolder(e.target.value)}
                          placeholder="e.g., uploads"
                          className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 font-mono text-xs text-slate-900"
                        />
                      )}
                    </div>

                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Config File (Optional · YAML/JSON)</label>
                      <select
                        value={infSelectedConfig}
                        onChange={(e) => setInfSelectedConfig(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      >
                        <option value="">None (Use Default / UI Settings)</option>
                        {infConfigs.map((c) => (
                          <option key={c.name} value={c.name}>
                            {c.name} ({c.format})
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="mt-4 grid gap-4 sm:grid-cols-3">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Run Name (MLflow-style)</label>
                      <input
                        value={infRunName}
                        onChange={(e) => setInfRunName(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                        placeholder="eval-run-01"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Output Folder (output/)</label>
                      <FolderPickerInput value={infOutputDir} onChange={setInfOutputDir} placeholder="inference_runs" title="Select Live Inference Output Folder" />
                    </div>
                    <div className="flex items-end text-[11px] text-slate-500">
                      {infSelectedConfig
                        ? `Active config '${infSelectedConfig}' overrides matching keys (conf, classes, imgsz, boxes, masks, auto_resize).`
                        : 'No config selected — running with default / UI settings below.'}
                    </div>
                  </div>

                  {(infModelTask === 'vlm' || infModelTask === 'ocr') && (
                    <div className="mt-4">
                      <label className="mb-1 block text-xs font-semibold text-slate-700">
                        {infModelTask === 'vlm' ? 'VLM Prompt / Instruction' : 'OCR Target / Language Hint (Optional)'}
                      </label>
                      <input
                        value={infPrompt}
                        onChange={(e) => setInfPrompt(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                        placeholder={infModelTask === 'vlm' ? 'e.g., Describe safety hazards or count objects in this frame' : 'e.g., Extract license plates or serial numbers'}
                      />
                    </div>
                  )}

                  {/* Model Input Size & Auto-Resize Policy */}
                  <div className="mt-4 grid gap-4 rounded-xl border border-slate-200 bg-slate-50/70 p-4 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Model Input Width (px)</label>
                      <input
                        type="number"
                        min={16}
                        placeholder="Auto (Native)"
                        value={infInputWidth}
                        onChange={(e) => setInfInputWidth(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Model Input Height (px)</label>
                      <input
                        type="number"
                        min={16}
                        placeholder="Auto (Native)"
                        value={infInputHeight}
                        onChange={(e) => setInfInputHeight(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div className="flex flex-col justify-center">
                      <label className="flex cursor-pointer items-center gap-2 text-xs font-semibold text-slate-800">
                        <input
                          type="checkbox"
                          checked={infAutoResize}
                          onChange={(e) => setInfAutoResize(e.target.checked)}
                          className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                        />
                        Auto-Resize Video to Input Size
                      </label>
                      <span className="mt-1 text-[11px] text-slate-500">
                        {infAutoResize
                          ? 'Mismatched videos will be resized automatically.'
                          : 'Strict mode: rejects videos whose resolution differs.'}
                      </span>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Resize Mode</label>
                      <select
                        disabled={!infAutoResize}
                        value={infResizeMode}
                        onChange={(e) => setInfResizeMode(e.target.value as 'letterbox' | 'stretch')}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 disabled:opacity-50"
                      >
                        <option value="letterbox">Letterbox (Preserve Aspect)</option>
                        <option value="stretch">Stretch (Exact W×H)</option>
                      </select>
                    </div>
                  </div>

                  <div className="mt-4 grid gap-4 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Every Nth Frame</label>
                      <input
                        type="number"
                        min={1}
                        value={infEveryNth}
                        onChange={(e) => setInfEveryNth(Math.max(1, Number(e.target.value)))}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Confidence Threshold</label>
                      <input
                        type="number"
                        step={0.05}
                        min={0}
                        max={1}
                        value={infConfThreshold}
                        onChange={(e) => setInfConfThreshold(Number(e.target.value))}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Max Frames</label>
                      <input
                        type="number"
                        min={1}
                        max={500}
                        value={infMaxFrames}
                        onChange={(e) => setInfMaxFrames(Math.max(1, Number(e.target.value)))}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div className="flex flex-col justify-end gap-2">
                      <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-slate-700">
                        <input
                          type="checkbox"
                          checked={infSaveFrames}
                          onChange={(e) => setInfSaveFrames(e.target.checked)}
                          className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600"
                        />
                        Save individual frames
                      </label>
                      <button
                        disabled={infRunning || (infInputMode === 'single' ? !infSelectedVideo : !infVideoFolder.trim())}
                        onClick={async () => {
                          setInfRunning(true);
                          setError(null);
                          try {
                            const res = await api.runInference({
                              video_relative_path: infInputMode === 'single' ? infSelectedVideo : undefined,
                              video_folder_relative_path: infInputMode === 'folder' ? infVideoFolder.trim() : undefined,
                              model_name: infSelectedModel,
                              config_name: infSelectedConfig || null,
                              output_relative_dir: infOutputDir.trim() || 'inference_runs',
                              run_name: infRunName || 'inference-run',
                              model_task: infModelTask,
                              prompt: infPrompt || undefined,
                              every_nth: infEveryNth,
                              conf_threshold: infConfThreshold,
                              max_frames: infMaxFrames,
                              input_width: infInputWidth ? Number(infInputWidth) : null,
                              input_height: infInputHeight ? Number(infInputHeight) : null,
                              auto_resize: infAutoResize,
                              resize_mode: infResizeMode,
                              save_frames: infSaveFrames,
                            });
                            setInfActiveRun(res.run);
                            const all = await api.inferenceRuns();
                            setInfRuns(all.runs);
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfRunning(false);
                          }
                        }}
                        className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-50"
                      >
                        <Play className="h-3.5 w-3.5" /> {infRunning ? 'Running Inference...' : 'Run Live Inference'}
                      </button>
                    </div>
                  </div>
                </section>

                {/* Active Run Telemetry: Video + KPIs + SVG Charts + Exports */}
                {infActiveRun && (
                  <div className="space-y-6">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-200 bg-white px-5 py-3 shadow-2xs">
                      <div className="text-xs font-semibold text-slate-800">
                        Active Run: <span className="font-mono text-indigo-700">{infActiveRun.run_name || infActiveRun.run_id}</span>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <a
                          href={`/api/v1/inference/runs/${encodeURIComponent(infActiveRun.run_id)}/export?fmt=csv`}
                          download
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <Download className="h-3.5 w-3.5" /> Export CSV
                        </a>
                        <a
                          href={`/api/v1/inference/runs/${encodeURIComponent(infActiveRun.run_id)}/export?fmt=json`}
                          download
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <Download className="h-3.5 w-3.5" /> Export JSON
                        </a>
                        <a
                          href={`/api/v1/inference/runs/${encodeURIComponent(infActiveRun.run_id)}/export?fmt=html`}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
                        >
                          <Activity className="h-3.5 w-3.5" /> Open Interactive Plotly Dashboard
                        </a>
                      </div>
                    </div>
                    <div className="grid gap-4 sm:grid-cols-4">
                      {[
                        { label: 'Mean Latency', value: `${infActiveRun.metrics.mean_latency_ms} ms`, sub: `${infActiveRun.model_name} (${infActiveRun.model_task || 'detection'})` },
                        { label: 'P95 Latency', value: `${infActiveRun.metrics.p95_latency_ms} ms`, sub: `${infActiveRun.metrics.frames_evaluated} frames evaluated` },
                        { label: 'Mean Throughput', value: `${infActiveRun.metrics.mean_fps} FPS`, sub: infActiveRun.params?.auto_resized ? `Resized: ${String(infActiveRun.params.native_resolution)} → ${String(infActiveRun.params.effective_resolution)}` : `Native: ${String(infActiveRun.params?.native_resolution || 'auto')}` },
                        { label: 'Total Detections', value: String(infActiveRun.metrics.total_detections), sub: `Mean conf: ${infActiveRun.metrics.mean_confidence}` },
                      ].map((kpi) => (
                        <div key={kpi.label} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                          <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">{kpi.label}</div>
                          <div className="mt-2 text-2xl font-bold text-slate-900 tabular-nums">{kpi.value}</div>
                          <div className="mt-1 truncate text-xs text-slate-500">{kpi.sub}</div>
                        </div>
                      ))}
                    </div>

                    <div className="grid gap-6 lg:grid-cols-2">
                      {/* Video Playback */}
                      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                          <h3 className="text-xs font-semibold text-slate-900 uppercase">
                            {infActiveRun.annotated_video_relative_path ? 'Annotated Predictions (Boxes + Masks)' : 'Evaluated Video Playback'}
                          </h3>
                          <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-indigo-700">
                            {infActiveRun.runtime_backend || 'telemetry_probe'}
                          </span>
                        </div>
                        <video
                          key={infActiveRun.annotated_video_relative_path || infActiveRun.video_relative_path}
                          src={
                            infActiveRun.annotated_video_relative_path
                              ? `/api/v1/media/preview?root_alias=output&relative_path=${encodeURIComponent(infActiveRun.annotated_video_relative_path)}`
                              : `/api/v1/media/preview?root_alias=input&relative_path=${encodeURIComponent(infActiveRun.video_relative_path)}`
                          }
                          controls
                          className="aspect-video w-full rounded-xl bg-black"
                        />
                        {infActiveRun.class_counts && Object.keys(infActiveRun.class_counts).length > 0 && (
                          <div className="mt-3 flex flex-wrap gap-1.5">
                            {Object.entries(infActiveRun.class_counts).map(([cls, cnt]) => (
                              <span key={cls} className="rounded-md bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-600/20">
                                {cls}: {cnt}
                              </span>
                            ))}
                          </div>
                        )}
                      </section>

                      {/* Per-Frame SVG Charts */}
                      <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                        <div>
                          <div className="mb-2 flex items-center justify-between">
                            <h3 className="text-xs font-semibold text-slate-900 uppercase">Per-Frame Latency (ms)</h3>
                            <span className="text-[11px] text-slate-500">Lower is faster</span>
                          </div>
                          {(() => {
                            const pts = infActiveRun.series || [];
                            const maxLat = Math.max(1, ...pts.map((p) => p.latency_ms));
                            const poly = pts
                              .map((p, i) => {
                                const x = pts.length > 1 ? (i / (pts.length - 1)) * 380 + 10 : 200;
                                const y = 90 - (p.latency_ms / maxLat) * 75;
                                return `${x.toFixed(1)},${y.toFixed(1)}`;
                              })
                              .join(' ');
                            return (
                              <svg viewBox="0 0 400 100" className="h-28 w-full rounded-xl bg-slate-950 p-2">
                                <polyline fill="none" stroke="#818cf8" strokeWidth="2.5" points={poly} />
                              </svg>
                            );
                          })()}
                        </div>

                        <div>
                          <div className="mb-2 flex items-center justify-between">
                            <h3 className="text-xs font-semibold text-slate-900 uppercase">Mean Confidence Over Time</h3>
                            <span className="text-[11px] text-slate-500">0.0 – 1.0</span>
                          </div>
                          {(() => {
                            const pts = infActiveRun.series || [];
                            const poly = pts
                              .map((p, i) => {
                                const x = pts.length > 1 ? (i / (pts.length - 1)) * 380 + 10 : 200;
                                const y = 90 - Math.min(1, Math.max(0, p.avg_confidence)) * 75;
                                return `${x.toFixed(1)},${y.toFixed(1)}`;
                              })
                              .join(' ');
                            return (
                              <svg viewBox="0 0 400 100" className="h-28 w-full rounded-xl bg-slate-950 p-2">
                                <polyline fill="none" stroke="#34d399" strokeWidth="2.5" points={poly} />
                              </svg>
                            );
                          })()}
                        </div>
                      </section>
                    </div>
                  </div>
                )}

                {/* MLflow-Style Tracked Runs Comparison Table */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <h2 className="mb-4 text-sm font-semibold text-slate-900">MLflow-Style Tracked Inference Runs ({infRuns.length})</h2>
                  {infRuns.length === 0 ? (
                    <div className="rounded-xl border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
                      No inference runs logged yet. Select a model and video above to log your first run.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead>
                          <tr className="border-b border-slate-200 text-[11px] font-semibold text-slate-500 uppercase">
                            <th className="py-2 pr-4">Run Name</th>
                            <th className="py-2 pr-4">Model</th>
                            <th className="py-2 pr-4">Task</th>
                            <th className="py-2 pr-4">Resolution</th>
                            <th className="py-2 pr-4">Mean ms</th>
                            <th className="py-2 pr-4">P95 ms</th>
                            <th className="py-2 pr-4">FPS</th>
                            <th className="py-2">Confidence</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {infRuns.map((r) => (
                            <tr
                              key={r.run_id}
                              onClick={() => setInfActiveRun(r)}
                              className={`cursor-pointer transition hover:bg-indigo-50/60 ${infActiveRun?.run_id === r.run_id ? 'bg-indigo-50/80 font-semibold' : ''}`}
                            >
                              <td className="py-2.5 pr-4 text-slate-900">{r.run_name || r.run_id}</td>
                              <td className="py-2.5 pr-4 font-mono text-slate-700">{r.model_name}</td>
                              <td className="py-2.5 pr-4 uppercase text-slate-600">{r.model_task || 'detection'}</td>
                              <td className="py-2.5 pr-4 font-mono text-slate-600">
                                {String(r.params?.effective_resolution || r.params?.native_resolution || 'native')}
                                {r.params?.auto_resized ? ' (resized)' : ''}
                              </td>
                              <td className="py-2.5 pr-4 tabular-nums">{r.metrics.mean_latency_ms}</td>
                              <td className="py-2.5 pr-4 tabular-nums">{r.metrics.p95_latency_ms}</td>
                              <td className="py-2.5 pr-4 tabular-nums">{r.metrics.mean_fps}</td>
                              <td className="py-2.5 tabular-nums">{r.metrics.mean_confidence}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>
              </div>
            )}

            {/* AUTO DEPTH (VO-029) */}
            {tab === 'auto_depth' && (
              <div className="space-y-6">
                {/* Top Default Depth Model Cards */}
                <div className="grid gap-4 sm:grid-cols-3">
                  {depthModels.map((m) => (
                    <div key={m.model_id} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-sm font-bold text-slate-900">{m.display_name}</span>
                        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${m.available ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
                          {m.available ? 'Ready' : m.depth_type}
                        </span>
                      </div>
                      <div className="mb-2 text-xs text-slate-600">Type: {m.depth_type}</div>
                      {m.unavailable_reason && <p className="text-xs text-slate-500">{m.unavailable_reason}</p>}
                    </div>
                  ))}
                </div>

                {/* Automatic Depth Estimation Card */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Automatic Depth Estimation</h2>
                      <p className="text-xs text-slate-500">
                        Generate 16-bit lossless depth maps &amp; colorized depth previews on <strong>{selectedImages.length}</strong> selected images from <code className="font-mono">{imgRoot}/</code>.
                      </p>
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                      {infUploadingModel ? 'Uploading...' : 'Upload Custom Depth Model (./models/)'}
                      <input
                        type="file"
                        accept=".pth,.pt,.safetensors,.onnx"
                        className="hidden"
                        onChange={async (e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          setInfUploadingModel(true);
                          setError(null);
                          try {
                            const up = await api.uploadInferenceModel(file);
                            api.depthModels().then((d) => setDepthModels(d.models)).catch(() => {});
                            api.inferenceModels().then((r) => setInfModels(r.models)).catch(() => {});
                            setDepthModelChoice(up.name);
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfUploadingModel(false);
                            e.target.value = '';
                          }
                        }}
                      />
                    </label>
                  </div>

                  {/* Video Source Picker & Quick Upload */}
                  <div className="grid gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 sm:grid-cols-4">
                    <div className="sm:col-span-2">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Select Video (from Video Studio / input/)</label>
                      <select value={samVideoPath || (sources[0]?.relative_path ?? '')} onChange={(e) => setSamVideoPath(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900">
                        {sources.length === 0 && <option value="">No videos uploaded yet</option>}
                        {sources.map((s) => (
                          <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Sample Every Nth Frame</label>
                      <input type="number" min={1} value={samVideoEveryNth} onChange={(e) => setSamVideoEveryNth(Math.max(1, Number(e.target.value)))} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div className="flex items-end gap-2">
                      <label className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100">
                        {uploadingVideo ? 'Uploading...' : 'Upload Video'}
                        <input
                          type="file"
                          accept="video/*"
                          className="hidden"
                          onChange={async (e) => {
                            const file = e.target.files?.[0];
                            if (!file) return;
                            setUploadingVideo(true);
                            setError(null);
                            try {
                              const up = await api.uploadVideo(file);
                              const list = await api.sources(sourceSubdir);
                              setSources(list.items);
                              setSamVideoPath(up.relative_path);
                            } catch (err) {
                              setError(String(err));
                            } finally {
                              setUploadingVideo(false);
                              e.target.value = '';
                            }
                          }}
                        />
                      </label>
                      <button
                        disabled={samExtractingVideo || !(samVideoPath || sources[0]?.relative_path)}
                        onClick={() => {
                          const targetVid = samVideoPath || sources[0]?.relative_path;
                          if (targetVid) extractAndSelectFrames(targetVid, 'depth_frames', 'depth');
                        }}
                        className="flex-1 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {samExtractingVideo ? 'Extracting...' : 'Load Frames'}
                      </button>
                    </div>
                  </div>

                  {/* Depth Controls (No Polygons) */}
                  <div className="grid gap-3 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Depth Model</label>
                      <select value={depthModelChoice} onChange={(e) => setDepthModelChoice(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="depth-anything-v2-large">Depth Anything V2 (Default)</option>
                        <option value="depth-anything-v2-metric">Depth Anything V2 (Metric)</option>
                        {infModels
                          .filter((m) => /depth|dpt|midas/i.test(m.name))
                          .map((m) => (
                            <option key={m.name} value={m.name}>{m.name} (Uploaded · {m.format})</option>
                          ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Depth Map Colormap</label>
                      <select value={depthColormap} onChange={(e) => setDepthColormap(e.target.value as 'inferno' | 'viridis' | 'plasma' | 'magma' | 'grayscale')} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="inferno">Inferno</option>
                        <option value="viridis">Viridis</option>
                        <option value="plasma">Plasma</option>
                        <option value="magma">Magma</option>
                        <option value="grayscale">Grayscale</option>
                      </select>
                    </div>
                    <div className="sm:col-span-2">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Folder (output/ or full path)</label>
                      <FolderPickerInput value={depthOutDir} onChange={setDepthOutDir} placeholder="depth_maps" title="Select Auto Depth Output Folder" />
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-4">
                    <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                      <input
                        type="checkbox"
                        checked={depthSaveFrames}
                        onChange={(e) => setDepthSaveFrames(e.target.checked)}
                        className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                      />
                      Also save individual depth frames (unchecked = save overlay video only)
                    </label>
                  </div>
                  <button
                    disabled={depthRunning || selectedImages.length === 0}
                    onClick={async () => {
                      setDepthRunning(true);
                      setDepthStatus(null);
                      setDepthVideoRel(null);
                      setError(null);
                      try {
                        const res = await api.runDepthPredict({
                          model_id: depthModelChoice,
                          input_root_alias: imgRoot,
                          relative_paths: selectedImages.slice(0, 20),
                          output_relative_dir: depthOutDir.trim() || 'depth_maps',
                          colormap: depthColormap,
                          save_frames: depthSaveFrames,
                        });
                        setDepthPreviews(res.preview_relative_paths || []);
                        setDepthVideoRel(res.overlay_video_relative_path || null);
                        const vidNote = res.overlay_video_file ? ` · Saved overlay video: ${res.overlay_video_file}` : '';
                        setDepthStatus(`Finished — processed ${res.images_processed} frame(s)${depthSaveFrames ? ' + saved frames' : ''} in ${res.output_dir}${vidNote}`);
                      } catch (err) {
                        setError(String(err));
                      } finally {
                        setDepthRunning(false);
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    {depthRunning ? 'Generating Depth Maps...' : 'Run Automatic Depth Estimation'}
                  </button>

                  {depthStatus && (
                    <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>{depthStatus}</span>
                    </div>
                  )}
                  {depthVideoRel && (
                    <div>
                      <div className="mb-1.5 text-xs font-semibold text-slate-700">Saved Depth Overlay Video</div>
                      <video
                        controls
                        className="max-h-72 w-full rounded-xl border border-slate-200 bg-black"
                        src={`/api/v1/media/preview?root_alias=output&relative_path=${encodeURIComponent(depthVideoRel)}`}
                      />
                    </div>
                  )}

                  {depthPreviews.length > 0 && (
                    <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-4">
                      {depthPreviews.map((p) => (
                        <div key={p} className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                          <img src={`/api/v1/media/preview?root_alias=output&relative_path=${encodeURIComponent(p)}`} alt={p} className="aspect-video w-full object-cover" />
                          <div className="truncate px-2 py-1 font-mono text-[10px] text-slate-600">{p}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              </div>
            )}

            {/* AUTO DETECT (VO-031) */}
            {tab === 'auto_detect' && (
              <div className="space-y-6">
                {/* Top Default Detection Model Cards */}
                <div className="grid gap-4 sm:grid-cols-3">
                  {detModels.map((m) => (
                    <div key={m.model_id} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-sm font-bold text-slate-900">{m.display_name}</span>
                        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${m.available ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
                          {m.available ? 'Ready' : 'Default'}
                        </span>
                      </div>
                      <div className="mb-2 text-xs text-slate-600">Modes: {m.supported_modes.join(', ')}</div>
                      {m.unavailable_reason && <p className="text-xs text-slate-500">{m.unavailable_reason}</p>}
                    </div>
                  ))}
                </div>

                {/* Automatic Object Detection & Box Control Card */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Automatic Object Detection &amp; Box Control</h2>
                      <p className="text-xs text-slate-500">
                        Run Grounding DINO, RT-DETR-Large, or custom uploaded models on <strong>{selectedImages.length}</strong> selected images from <code className="font-mono">{imgRoot}/</code>.
                      </p>
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                      {infUploadingModel ? 'Uploading...' : 'Upload Detection Weight (./models/)'}
                      <input
                        type="file"
                        accept=".pt,.pth,.safetensors,.onnx"
                        className="hidden"
                        onChange={async (e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          setInfUploadingModel(true);
                          setError(null);
                          try {
                            const up = await api.uploadInferenceModel(file);
                            api.inferenceModels().then((r) => setInfModels(r.models)).catch(() => {});
                            setDetModelChoice(up.name);
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfUploadingModel(false);
                            e.target.value = '';
                          }
                        }}
                      />
                    </label>
                  </div>

                  {/* Video Source Picker & Quick Upload */}
                  <div className="grid gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 sm:grid-cols-4">
                    <div className="sm:col-span-2">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Select Video (from Video Studio / input/)</label>
                      <select value={samVideoPath || (sources[0]?.relative_path ?? '')} onChange={(e) => setSamVideoPath(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900">
                        {sources.length === 0 && <option value="">No videos uploaded yet</option>}
                        {sources.map((s) => (
                          <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Sample Every Nth Frame</label>
                      <input type="number" min={1} value={samVideoEveryNth} onChange={(e) => setSamVideoEveryNth(Math.max(1, Number(e.target.value)))} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div className="flex items-end gap-2">
                      <label className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100">
                        {uploadingVideo ? 'Uploading...' : 'Upload Video'}
                        <input
                          type="file"
                          accept="video/*"
                          className="hidden"
                          onChange={async (e) => {
                            const file = e.target.files?.[0];
                            if (!file) return;
                            setUploadingVideo(true);
                            setError(null);
                            try {
                              const up = await api.uploadVideo(file);
                              const list = await api.sources(sourceSubdir);
                              setSources(list.items);
                              setSamVideoPath(up.relative_path);
                            } catch (err) {
                              setError(String(err));
                            } finally {
                              setUploadingVideo(false);
                              e.target.value = '';
                            }
                          }}
                        />
                      </label>
                      <button
                        disabled={samExtractingVideo || !(samVideoPath || sources[0]?.relative_path)}
                        onClick={() => {
                          const targetVid = samVideoPath || sources[0]?.relative_path;
                          if (targetVid) extractAndSelectFrames(targetVid, 'detect_frames', 'det');
                        }}
                        className="flex-1 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {samExtractingVideo ? 'Extracting...' : 'Load Frames'}
                      </button>
                    </div>
                  </div>

                  {/* Detection Controls */}
                  <div className="grid gap-3 sm:grid-cols-5">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Detection Model</label>
                      <select value={detModelChoice} onChange={(e) => setDetModelChoice(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="grounding-dino-tiny">Grounding DINO Tiny (Default)</option>
                        <option value="rtdetr-l">RT-DETR-Large (Default)</option>
                        {infModels
                          .filter((m) => /yolo|rtdetr|detr|dino|detect|ssd|rcnn|fcos/i.test(m.name) && !/depth|sam|seg/i.test(m.name))
                          .map((m) => (
                            <option key={m.name} value={m.name}>{m.name} (Uploaded · {m.format})</option>
                          ))}
                      </select>
                    </div>
                    <div className="sm:col-span-2">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Class Labels (quoted, comma-separated)</label>
                      <input value={detPrompt} onChange={(e) => setDetPrompt(e.target.value)} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs" placeholder='"person", "car", "cup"' />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Max Boxes / Conf</label>
                      <div className="flex gap-1.5">
                        <input type="number" min={1} max={200} value={detMaxBoxes} onChange={(e) => setDetMaxBoxes(Number(e.target.value))} className="w-1/2 rounded-lg border border-slate-300 px-2 py-1.5 text-xs tabular-nums" title="Max boxes per image" />
                        <input type="number" step={0.05} min={0.05} max={0.95} value={detThreshold} onChange={(e) => setDetThreshold(Number(e.target.value))} className="w-1/2 rounded-lg border border-slate-300 px-2 py-1.5 text-xs tabular-nums" title="Confidence threshold" />
                      </div>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Folder (output/ or full path)</label>
                      <FolderPickerInput value={detOutDir} onChange={setDetOutDir} placeholder="grounding_dino_boxes" title="Select Auto Detect Output Folder" />
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-4">
                    <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                      <input
                        type="checkbox"
                        checked={detSaveFrames}
                        onChange={(e) => setDetSaveFrames(e.target.checked)}
                        className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                      />
                      Also save individual detection frames (unchecked = save overlay video only)
                    </label>
                  </div>
                  <button
                    disabled={detRunning || selectedImages.length === 0}
                    onClick={async () => {
                      setDetRunning(true);
                      setDetStatus(null);
                      setDetVideoRel(null);
                      setError(null);
                      try {
                        const res = await api.runDetectionPredict({
                          model_id: detModelChoice,
                          input_root_alias: imgRoot,
                          relative_paths: selectedImages.slice(0, 20),
                          text_prompt: detPrompt,
                          max_boxes: detMaxBoxes,
                          box_threshold: detThreshold,
                          output_relative_dir: detOutDir.trim() || 'grounding_dino_boxes',
                          save_frames: detSaveFrames,
                        });
                        setDetPreviews(res.preview_relative_paths || []);
                        setDetVideoRel(res.overlay_video_relative_path || null);
                        const vidNote = res.overlay_video_file ? ` · Saved overlay video: ${res.overlay_video_file}` : '';
                        setDetStatus(`Finished — detected ${res.total_boxes} box(es) across ${res.images_processed} frame(s)${detSaveFrames ? ' + saved frames' : ''} in ${res.output_dir}${vidNote}`);
                      } catch (err) {
                        setError(String(err));
                      } finally {
                        setDetRunning(false);
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    {detRunning ? 'Running Automatic Detection...' : 'Run Automatic Detection'}
                  </button>

                  {detStatus && (
                    <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>{detStatus}</span>
                    </div>
                  )}
                  {detVideoRel && (
                    <div>
                      <div className="mb-1.5 text-xs font-semibold text-slate-700">Saved Detection Overlay Video</div>
                      <video
                        controls
                        className="max-h-72 w-full rounded-xl border border-slate-200 bg-black"
                        src={`/api/v1/media/preview?root_alias=output&relative_path=${encodeURIComponent(detVideoRel)}`}
                      />
                    </div>
                  )}

                  {detPreviews.length > 0 && (
                    <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-4">
                      {detPreviews.map((p) => (
                        <div key={p} className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                          <img src={`/api/v1/media/preview?root_alias=output&relative_path=${encodeURIComponent(p)}`} alt={p} className="aspect-video w-full object-cover" />
                          <div className="truncate px-2 py-1 font-mono text-[10px] text-slate-600">{p}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>

                <div className="hidden">
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-3 text-sm font-semibold text-slate-900">Depth Calculation Models (VO-029)</h2>
                    <div className="space-y-2.5">
                      {depthModels.map((m) => (
                        <div key={m.model_id} className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-900">{m.display_name}</span>
                            <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[10px] font-semibold text-indigo-700 uppercase">{m.depth_type}</span>
                          </div>
                          {m.unavailable_reason && <p className="mt-1 text-[11px] text-slate-500">{m.unavailable_reason}</p>}
                        </div>
                      ))}
                    </div>
                  </section>

                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-3 text-sm font-semibold text-slate-900">Object Detection Models (VO-031)</h2>
                    <div className="space-y-2.5">
                      {detModels.map((m) => (
                        <div key={m.model_id} className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-900">{m.display_name}</span>
                            <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-700">GPU Extra</span>
                          </div>
                          <div className="mt-1 text-[11px] text-slate-600">Modes: {m.supported_modes.join(', ')}</div>
                          {m.unavailable_reason && <p className="mt-1 text-[11px] text-slate-500">{m.unavailable_reason}</p>}
                        </div>
                      ))}
                    </div>
                  </section>
                </div>

                <div className="grid gap-6 sm:grid-cols-2">
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <div className="mb-3 flex items-center justify-between">
                      <h2 className="text-sm font-semibold text-slate-900">Bounding-Box Export (COCO / YOLO / Label Studio)</h2>
                      <div className="flex gap-2">
                        <select value={boxExportFmt} onChange={(e) => setBoxExportFmt(e.target.value as 'coco' | 'yolo' | 'label_studio')} className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs">
                          <option value="coco">COCO JSON</option>
                          <option value="yolo">YOLO TXT</option>
                          <option value="label_studio">Label Studio</option>
                        </select>
                        <button
                          onClick={async () => {
                            setError(null);
                            try {
                              let r = await api.exportBoxes({
                                format: boxExportFmt,
                                output_relative_dir: detOutDir.trim() || 'grounding_dino_boxes',
                              });
                              const isEmpty = !r.data || (typeof r.data === 'object' && Object.keys(r.data as Record<string, unknown>).length === 0) || (Array.isArray(r.data) && r.data.length === 0);
                              if (isEmpty) {
                                r = await api.exportBoxes({
                                  format: boxExportFmt,
                                  tasks: [{ image_url: 'sample_01.jpg', original_width: 640, original_height: 360, detections: [{ label: 'Object', box_xyxy: [64, 36, 320, 180], score: 0.93 }] }],
                                });
                              }
                              const text = typeof r.data === 'string' ? r.data : JSON.stringify(r.data, null, 2);
                              setBoxExportOut(text);
                              const blob = new Blob([text], { type: 'application/json' });
                              const url = URL.createObjectURL(blob);
                              const a = document.createElement('a');
                              a.href = url;
                              a.download = `detections_${boxExportFmt}.json`;
                              a.click();
                              URL.revokeObjectURL(url);
                            } catch (err) {
                              setError(String(err));
                            }
                          }}
                          className="rounded-lg bg-indigo-600 px-3 py-1 text-xs font-semibold text-white hover:bg-indigo-700"
                        >
                          Export Labels
                        </button>
                      </div>
                    </div>
                    {boxExportOut && <pre className="max-h-56 overflow-auto rounded-xl bg-slate-950 p-3 text-[11px] text-emerald-300">{boxExportOut}</pre>}
                  </section>
                </div>
              </div>
            )}

            {/* MODEL EVALUATION (TIDE DIAGNOSTICS) */}
            {tab === 'tide_eval' && (
              <div className="space-y-6">
                {/* Plain-English TIDE Legend */}
                <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
                  {[
                    { code: 'Cls', name: 'Classification', desc: 'Right box, wrong class label', color: 'bg-amber-50 text-amber-800 border-amber-200' },
                    { code: 'Loc', name: 'Localization', desc: 'Right class, loose box overlap', color: 'bg-orange-50 text-orange-800 border-orange-200' },
                    { code: 'Both', name: 'Cls + Loc', desc: 'Wrong class and loose box', color: 'bg-purple-50 text-purple-800 border-purple-200' },
                    { code: 'Dupe', name: 'Duplicate', desc: 'Extra box on same object (tune NMS)', color: 'bg-sky-50 text-sky-800 border-sky-200' },
                    { code: 'Bg', name: 'Background FP', desc: 'False detection on background', color: 'bg-rose-50 text-rose-800 border-rose-200' },
                    { code: 'Miss', name: 'Missed GT', desc: 'Object not detected at all', color: 'bg-slate-100 text-slate-800 border-slate-200' },
                  ].map((item) => (
                    <div key={item.code} className={`rounded-xl border p-3 ${item.color}`}>
                      <div className="text-xs font-bold">{item.code} · {item.name}</div>
                      <div className="mt-0.5 text-[11px] opacity-85">{item.desc}</div>
                    </div>
                  ))}
                </div>

                {/* Ground Truth & Predictions Input Card */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Evaluate Detector Predictions vs. Ground Truth</h2>
                      <p className="text-xs text-slate-500">Upload JSON files or paste/edit boxes below, set your IoU threshold, and run TIDE error diagnostics.</p>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="flex items-center gap-2 text-xs font-semibold text-slate-700">
                        IoU Threshold
                        <input
                          type="number"
                          step={0.05}
                          min={0.1}
                          max={0.95}
                          value={tideIou}
                          onChange={(e) => setTideIou(Number(e.target.value))}
                          className="w-20 rounded-lg border border-slate-300 px-2 py-1 text-xs tabular-nums"
                        />
                      </label>
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            const gt = JSON.parse(tideGtJson);
                            const preds = JSON.parse(tidePredJson);
                            const res = await api.evaluateTide({
                              ground_truth: gt,
                              predictions: preds,
                              pos_iou_threshold: tideIou,
                            });
                            setTideOut(res);
                          } catch (err) {
                            setError(`TIDE evaluation failed: ${String(err)}`);
                          }
                        }}
                        className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Run TIDE Evaluation
                      </button>
                    </div>
                  </div>

                  <div className="grid gap-4 lg:grid-cols-2">
                    <div>
                      <div className="mb-1.5 flex items-center justify-between">
                        <label className="text-xs font-semibold text-slate-700">Ground Truth Boxes (JSON)</label>
                        <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">
                          Upload Ground Truth (.json)
                          <input
                            type="file"
                            accept=".json"
                            className="hidden"
                            onChange={async (e) => {
                              const f = e.target.files?.[0];
                              if (f) setTideGtJson(await f.text());
                              e.target.value = '';
                            }}
                          />
                        </label>
                      </div>
                      <textarea
                        rows={8}
                        value={tideGtJson}
                        onChange={(e) => setTideGtJson(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800"
                      />
                    </div>
                    <div>
                      <div className="mb-1.5 flex items-center justify-between">
                        <label className="text-xs font-semibold text-slate-700">Model Predictions (JSON)</label>
                        <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">
                          Upload Predictions (.json)
                          <input
                            type="file"
                            accept=".json"
                            className="hidden"
                            onChange={async (e) => {
                              const f = e.target.files?.[0];
                              if (f) setTidePredJson(await f.text());
                              e.target.value = '';
                            }}
                          />
                        </label>
                      </div>
                      <textarea
                        rows={8}
                        value={tidePredJson}
                        onChange={(e) => setTidePredJson(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800"
                      />
                    </div>
                  </div>
                </section>

                {/* Visual TIDE Results */}
                {tideOut && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-5">
                    <div className="grid gap-4 sm:grid-cols-4">
                      <div className="rounded-xl bg-emerald-50 p-4">
                        <div className="text-[11px] font-semibold text-emerald-700 uppercase">Precision</div>
                        <div className="mt-1 text-2xl font-bold text-emerald-900 tabular-nums">{(tideOut.precision * 100).toFixed(1)}%</div>
                      </div>
                      <div className="rounded-xl bg-indigo-50 p-4">
                        <div className="text-[11px] font-semibold text-indigo-700 uppercase">Recall</div>
                        <div className="mt-1 text-2xl font-bold text-indigo-900 tabular-nums">{(tideOut.recall * 100).toFixed(1)}%</div>
                      </div>
                      <div className="rounded-xl bg-slate-50 p-4">
                        <div className="text-[11px] font-semibold text-slate-600 uppercase">True Positives (TP)</div>
                        <div className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">{tideOut.counts.true_positive ?? 0}</div>
                      </div>
                      <div className="rounded-xl bg-rose-50 p-4">
                        <div className="text-[11px] font-semibold text-rose-700 uppercase">Total Errors</div>
                        <div className="mt-1 text-2xl font-bold text-rose-900 tabular-nums">
                          {(tideOut.counts.classification_error ?? 0) +
                            (tideOut.counts.localization_error ?? 0) +
                            (tideOut.counts.both_cls_and_loc ?? 0) +
                            (tideOut.counts.duplicate_error ?? 0) +
                            (tideOut.counts.background_error ?? 0) +
                            (tideOut.counts.missed_gt ?? 0)}
                        </div>
                      </div>
                    </div>

                    <div className="space-y-2.5">
                      <h3 className="text-xs font-semibold text-slate-900 uppercase">TIDE Error Breakdown</h3>
                      {[
                        { label: 'Classification Error (Cls)', key: 'classification_error', bar: 'bg-amber-500', tip: 'Add more labeled examples of confused classes.' },
                        { label: 'Localization Error (Loc)', key: 'localization_error', bar: 'bg-orange-500', tip: 'Tighten box annotations or increase input resolution.' },
                        { label: 'Duplicate Detection (Dupe)', key: 'duplicate_error', bar: 'bg-sky-500', tip: 'Lower NMS IoU threshold to merge duplicate boxes.' },
                        { label: 'Background False Positive (Bg)', key: 'background_error', bar: 'bg-rose-500', tip: 'Raise confidence threshold or add negative background frames.' },
                        { label: 'Missed Ground Truth (Miss)', key: 'missed_gt', bar: 'bg-slate-600', tip: 'Lower confidence threshold or extract hard frames for retraining.' },
                      ].map((row) => {
                        const val = tideOut.counts[row.key] ?? 0;
                        const maxVal = Math.max(1, ...Object.values(tideOut.counts));
                        return (
                          <div key={row.key} className="space-y-1">
                            <div className="flex items-center justify-between text-xs">
                              <span className="font-semibold text-slate-800">{row.label}</span>
                              <span className="text-slate-500">
                                <strong className="text-slate-900 tabular-nums">{val}</strong> · {row.tip}
                              </span>
                            </div>
                            <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                              <div className={`h-full rounded-full ${row.bar}`} style={{ width: `${Math.min(100, (val / maxVal) * 100)}%` }} />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </section>
                )}

                <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Self-Optimizing Auto-Labeling Loop (TIDE)</h2>
                      <p className="text-xs text-slate-500">
                        Deterministic closed-loop optimizer that tunes confidence threshold, max boxes, and prompt guidance using TIDE error counts. Only keeps changes that improve F1. Never modifies code or weights.
                      </p>
                    </div>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-3">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Max Iterations (1–15)</label>
                      <input type="number" min={1} max={15} value={optIterations} onChange={(e) => setOptIterations(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div className="sm:col-span-2">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Optional: Save Winning Config as Preset</label>
                      <input type="text" value={optPresetName} onChange={(e) => setOptPresetName(e.target.value)} placeholder="e.g. auto_detect_tuned_v1 (leave blank to skip)" className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs" />
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      disabled={optRunning}
                      onClick={async () => {
                        setOptRunning(true);
                        setError(null);
                        try {
                          const gt = JSON.parse(tideGtJson);
                          const pred = JSON.parse(tidePredJson);
                          const res = await api.autoOptimizeTide({
                            ground_truth: gt,
                            predictions: pred,
                            initial_box_threshold: detThreshold,
                            initial_max_boxes: detMaxBoxes,
                            initial_text_prompt: detPrompt,
                            iou_pos: tideIou,
                            max_iterations: optIterations,
                            save_preset_name: optPresetName.trim() || undefined,
                          });
                          setOptResult(res);
                        } catch (err) {
                          setError(String(err));
                        } finally {
                          setOptRunning(false);
                        }
                      }}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      {optRunning ? 'Optimizing...' : 'Run Self-Optimization Loop'}
                    </button>
                    {optResult && (
                      <button
                        onClick={() => {
                          setDetThreshold(optResult.best_config.box_threshold);
                          setDetMaxBoxes(optResult.best_config.max_boxes);
                          setTab('auto_detect');
                        }}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-300 bg-emerald-50 px-3.5 py-2 text-xs font-semibold text-emerald-800 hover:bg-emerald-100"
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Apply Winning Config to Auto Detect
                      </button>
                    )}
                  </div>

                  {optResult && (
                    <div className="space-y-4 pt-2">
                      <div className="grid gap-3 sm:grid-cols-4">
                        <div className="rounded-xl bg-slate-50 p-3">
                          <div className="text-[11px] font-semibold text-slate-500 uppercase">Baseline F1</div>
                          <div className="mt-1 text-xl font-bold text-slate-900 tabular-nums">{(optResult.baseline_metrics.f1 * 100).toFixed(1)}%</div>
                        </div>
                        <div className="rounded-xl bg-emerald-50 p-3">
                          <div className="text-[11px] font-semibold text-emerald-700 uppercase">Optimized F1</div>
                          <div className="mt-1 text-xl font-bold text-emerald-900 tabular-nums">
                            {(optResult.best_metrics.f1 * 100).toFixed(1)}% ({optResult.f1_gain >= 0 ? '+' : ''}{(optResult.f1_gain * 100).toFixed(1)}%)
                          </div>
                        </div>
                        <div className="rounded-xl bg-indigo-50 p-3">
                          <div className="text-[11px] font-semibold text-indigo-700 uppercase">Best Threshold</div>
                          <div className="mt-1 text-xl font-bold text-indigo-900 tabular-nums">{optResult.best_config.box_threshold}</div>
                        </div>
                        <div className="rounded-xl bg-indigo-50 p-3">
                          <div className="text-[11px] font-semibold text-indigo-700 uppercase">Best Max Boxes</div>
                          <div className="mt-1 text-xl font-bold text-indigo-900 tabular-nums">{optResult.best_config.max_boxes}</div>
                        </div>
                      </div>

                      {optResult.best_config.prompt_suggestions.length > 0 && (
                        <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-900">
                          <div className="font-semibold">Prompt &amp; Curation Guidance:</div>
                          <ul className="mt-1 list-disc pl-4 space-y-0.5">
                            {optResult.best_config.prompt_suggestions.map((s, idx) => (
                              <li key={idx}>{s}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      <div className="overflow-x-auto rounded-xl border border-slate-200">
                        <table className="w-full text-left text-xs">
                          <thead className="bg-slate-50 text-[11px] font-semibold text-slate-600 uppercase">
                            <tr>
                              <th className="px-3 py-2">Iter</th>
                              <th className="px-3 py-2">Threshold</th>
                              <th className="px-3 py-2">Max Boxes</th>
                              <th className="px-3 py-2">Dominant Error</th>
                              <th className="px-3 py-2">F1</th>
                              <th className="px-3 py-2">Status</th>
                              <th className="px-3 py-2">Action</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {optResult.history.map((h) => (
                              <tr key={h.iteration} className="bg-white">
                                <td className="px-3 py-2 font-mono">{h.iteration}</td>
                                <td className="px-3 py-2 font-mono">{h.box_threshold}</td>
                                <td className="px-3 py-2 font-mono">{h.max_boxes}</td>
                                <td className="px-3 py-2">{h.dominant_error}</td>
                                <td className="px-3 py-2 font-semibold tabular-nums">{(h.f1 * 100).toFixed(1)}%</td>
                                <td className="px-3 py-2">
                                  <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${h.kept ? 'bg-emerald-100 text-emerald-800' : 'bg-slate-100 text-slate-600'}`}>
                                    {h.kept ? 'Kept' : 'Rejected'}
                                  </span>
                                </td>
                                <td className="px-3 py-2 text-slate-600">{h.action}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </section>
              </div>
            )}

            {/* CONVERSION STUDIO */}
            {tab === 'conversion' && (
              <div className="space-y-6">
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <h2 className="mb-4 text-sm font-semibold text-slate-900">Runtime Conversion Capabilities</h2>
                  {convCaps && (
                    <div className="grid gap-3 sm:grid-cols-5">
                      {Object.entries(convCaps).map(([k, v]) => (
                        <div key={k} className={`rounded-xl border p-4 text-center ${v ? 'border-emerald-200 bg-emerald-50/50' : 'border-slate-200 bg-slate-50'}`}>
                          <div className="text-xs font-bold text-slate-700">{k.replace('_available', '').toUpperCase()}</div>
                          <div className={`mt-1 text-xs font-semibold ${v ? 'text-emerald-700' : 'text-slate-400'}`}>{v ? 'Installed' : 'Not Installed'}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>

                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Convert Model (PyTorch → ONNX / TorchScript / CoreML)</h2>
                      <p className="text-xs text-slate-500">Upload or select any model in <code className="font-mono">./models/</code> and export with automatic ONNX Runtime verification.</p>
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                      {infUploadingModel ? 'Uploading...' : 'Upload Model Weight (./models/)'}
                      <input
                        type="file"
                        accept=".pt,.pth,.safetensors,.onnx"
                        className="hidden"
                        onChange={async (e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          setInfUploadingModel(true);
                          setError(null);
                          try {
                            const up = await api.uploadInferenceModel(file);
                            api.inferenceModels().then((r) => setInfModels(r.models)).catch(() => {});
                            setConvModel(up.name);
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfUploadingModel(false);
                            e.target.value = '';
                          }
                        }}
                      />
                    </label>
                  </div>

                  <div className="grid gap-3 sm:grid-cols-6">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Source Model (./models/)</label>
                      <select value={convModel} onChange={(e) => setConvModel(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        {infModels.length === 0 && <option value="yolo11n-seg.pt">yolo11n-seg.pt</option>}
                        {infModels.map((m) => (
                          <option key={m.name} value={m.name}>{m.name} ({m.size_mb} MB)</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Target Format</label>
                      <select value={convFormat} onChange={(e) => setConvFormat(e.target.value as 'onnx' | 'jit' | 'torchscript' | 'coreml')} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="onnx">ONNX (.onnx)</option>
                        <option value="jit">PyTorch JIT (.jit.pt)</option>
                        <option value="torchscript">TorchScript (.torchscript)</option>
                        <option value="coreml">CoreML (.mlpackage)</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Precision</label>
                      <select value={convPrecision} onChange={(e) => setConvPrecision(e.target.value as 'fp32' | 'fp16' | 'int8')} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="fp32">FP32 (Full)</option>
                        <option value="fp16">FP16 (Half)</option>
                        <option value="int8">INT8 (Quantized)</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Input Size (imgsz)</label>
                      <input type="number" min={64} step={32} value={convImgsz} onChange={(e) => setConvImgsz(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">ONNX Opset</label>
                      <input type="number" min={11} max={21} value={convOpset} disabled={convFormat !== 'onnx'} onChange={(e) => setConvOpset(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums disabled:opacity-50" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Folder</label>
                      <FolderPickerInput value={convOutDir} onChange={setConvOutDir} placeholder="converted_models" title="Select Conversion Output Folder" />
                    </div>
                  </div>

                  <button
                    disabled={convRunning || !convModel}
                    onClick={async () => {
                      setConvRunning(true);
                      setConvResult(null);
                      setError(null);
                      try {
                        const res = await api.convertModel({
                          model_name: convModel,
                          target_format: convFormat,
                          precision: convPrecision,
                          imgsz: convImgsz,
                          opset: convOpset,
                          output_relative_dir: convOutDir.trim() || 'converted_models',
                        });
                        setConvResult(res);
                      } catch (err) {
                        setError(String(err));
                      } finally {
                        setConvRunning(false);
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    {convRunning ? 'Converting Model...' : 'Run Conversion'}
                  </button>

                  {convResult && (
                    <div className="flex flex-wrap items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs font-semibold text-emerald-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>
                        Finished — exported <code className="font-mono">{convResult.output_path}</code> ({convResult.size_mb} MB)
                        {convResult.onnxruntime_verified ? ' · ONNX Runtime Verified ✓' : ''}
                      </span>
                    </div>
                  )}
                </section>
              </div>
            )}

            {/* COPILOT & MCP TAB (BYOM: OPEN-WEIGHT LOCAL OR CLOUD API) */}
            {tab === 'copilot' && (
              <div className="grid gap-6 lg:grid-cols-12">
                <div className="space-y-6 lg:col-span-8">
                  {/* BYOM Provider Config */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">1. Model Provider (Open-Weight Local or Cloud API)</h2>
                    <p className="mb-4 text-xs text-slate-500">Bring your own local model (Ollama / vLLM / llama.cpp) or connect OpenAI / Gemini API. Datasets never leave your machine.</p>
                    <div className="grid gap-3 sm:grid-cols-2">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Provider</label>
                        <select
                          value={llmProvider}
                          onChange={(e) => {
                            const val = e.target.value as 'deterministic_local' | 'ollama' | 'vllm' | 'openai' | 'gemini';
                            setLlmProvider(val);
                            if (val === 'ollama') { setLlmEndpoint('http://127.0.0.1:11434/v1'); setLlmModel('qwen2.5:7b'); }
                            else if (val === 'vllm') { setLlmEndpoint('http://127.0.0.1:8000/v1'); setLlmModel('Qwen/Qwen2.5-7B-Instruct'); }
                            else if (val === 'openai') { setLlmEndpoint('https://api.openai.com/v1'); setLlmModel('gpt-4o-mini'); }
                            else if (val === 'gemini') { setLlmEndpoint('https://generativelanguage.googleapis.com/v1beta/openai/'); setLlmModel('gemini-2.5-flash'); }
                            else { setLlmEndpoint('local://builtin'); setLlmModel('rule-planner-v1'); }
                          }}
                          className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium"
                        >
                          <option value="ollama">Ollama (Local Open-Weight: Qwen / Llama / Mistral)</option>
                          <option value="vllm">vLLM / llama.cpp (Local OpenAI-Compatible)</option>
                          <option value="openai">OpenAI API (ChatGPT / GPT-4o)</option>
                          <option value="gemini">Google Gemini API</option>
                          <option value="deterministic_local">Built-in Offline Planner (No LLM Required)</option>
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Model Identifier</label>
                        <input type="text" value={llmModel} onChange={(e) => setLlmModel(e.target.value)} className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Endpoint URL</label>
                        <input type="text" value={llmEndpoint} onChange={(e) => setLlmEndpoint(e.target.value)} className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">API Key (Only for OpenAI / Gemini — never stored)</label>
                        <input type="password" value={llmApiKey} onChange={(e) => setLlmApiKey(e.target.value)} placeholder={llmProvider === 'openai' || llmProvider === 'gemini' ? 'sk-... / AIza...' : 'Not required for local models'} className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs" />
                      </div>
                    </div>
                    <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
                      <div className="text-xs text-slate-500">
                        {llmProvider === 'ollama' && (
                          <span>To load an open-weight model locally: <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-800">ollama pull {llmModel}</code></span>
                        )}
                      </div>
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            setLlmStatus(await api.agentTestConnection({ provider: llmProvider, endpoint: llmEndpoint, model: llmModel, api_key: llmApiKey }));
                          } catch (e) { setError(e instanceof Error ? e.message : 'Connection test failed'); }
                        }}
                        className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                      >
                        Test &amp; Load Model
                      </button>
                    </div>
                    {llmStatus && (
                      <div className={`mt-3 rounded-xl p-3 text-xs ${llmStatus.connected ? 'bg-emerald-50 text-emerald-900' : 'bg-amber-50 text-amber-900'}`}>
                        <strong>{llmStatus.connected ? 'Loaded & Connected:' : 'Not Connected:'}</strong> {llmStatus.message}
                        {llmStatus.available_models && llmStatus.available_models.length > 0 && (
                          <div className="mt-1.5 flex flex-wrap gap-1.5">
                            {llmStatus.available_models.map((m) => (
                              <button key={m} onClick={() => setLlmModel(m)} className="rounded bg-white px-2 py-0.5 font-mono text-[11px] ring-1 ring-emerald-200 hover:bg-emerald-100">
                                {m}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </section>

                  {/* Plain-English Prompt -> MCP Plan -> Approval Gate */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">2. Plain-English Workflow Request</h2>
                    <p className="mb-3 text-xs text-slate-500">Describe what you want in plain English. Copilot generates a typed MCP plan for your approval before running.</p>
                    <textarea
                      rows={3}
                      value={copilotPrompt}
                      onChange={(e) => setCopilotPrompt(e.target.value)}
                      className="w-full rounded-xl border border-slate-300 p-3 text-sm"
                    />
                    <div className="mt-3 flex justify-end">
                      <button
                        onClick={async () => {
                          setError(null);
                          setCopilotDispatched([]);
                          try {
                            setCopilotPlan(await api.agentPlan({ prompt: copilotPrompt, provider: llmProvider, model: llmModel, endpoint: llmEndpoint, selected_videos: selected }));
                          } catch (e) { setError(e instanceof Error ? e.message : 'Planning failed'); }
                        }}
                        className="rounded-xl bg-indigo-600 px-5 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Generate MCP Execution Plan
                      </button>
                    </div>

                    {copilotPlan && (
                      <div className="mt-5 rounded-xl border border-indigo-200 bg-indigo-50/40 p-4">
                        <div className="mb-3 flex items-center justify-between">
                          <div>
                            <span className="text-xs font-bold text-indigo-950">Plan {copilotPlan.id}</span>
                            <span className="ml-2 rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">{copilotPlan.status}</span>
                          </div>
                          <button
                            onClick={async () => {
                              setError(null);
                              try {
                                const res = await api.agentExecute(copilotPlan.id, true);
                                setCopilotDispatched(res.dispatched);
                                setJobs((await api.jobs()).items);
                              } catch (e) { setError(e instanceof Error ? e.message : 'Execution failed'); }
                            }}
                            className="rounded-lg bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700"
                          >
                            Approve &amp; Run via MCP
                          </button>
                        </div>
                        <div className="space-y-2">
                          {copilotPlan.steps.map((s, idx) => (
                            <div key={idx} className="rounded-lg bg-white p-3 font-mono text-xs ring-1 ring-slate-200">
                              <div className="font-bold text-slate-900">{idx + 1}. {s.tool}</div>
                              <div className="mt-1 text-[11px] text-slate-600">{JSON.stringify(s.arguments)}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {copilotDispatched.length > 0 && (
                      <div className="mt-4 rounded-xl bg-emerald-50 p-4 text-xs text-emerald-900">
                        <div className="mb-1.5 font-bold">MCP Dispatch Results:</div>
                        {copilotDispatched.map((d, i) => (
                          <div key={i} className="font-mono text-[11px]">
                            • {d.tool}: <strong>{d.status}</strong> {d.job_id ? `(Job ${d.job_id.slice(0, 8)} — check Jobs tab)` : d.reason || d.note || ''}
                          </div>
                        ))}
                      </div>
                    )}
                  </section>
                </div>

                {/* Right 4 cols: Live MCP Tool Discovery + Advisors & Active Learning */}
                <div className="space-y-5 lg:col-span-4">
                  <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">MCP Tool Registry</h2>
                    <p className="mb-4 text-xs text-slate-500">
                      Server: <code className="font-mono">{mcpInfo?.server_name ?? 'visionops-studio'}</code> ({mcpInfo?.transport ?? 'streamable-http'})
                    </p>
                    <div className="space-y-2.5">
                      {(mcpInfo?.tools ?? []).map((t) => (
                        <div key={t.name} className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                          <div className="flex items-center justify-between">
                            <span className="font-mono text-xs font-bold text-indigo-700">{t.name}</span>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${t.requires_approval ? 'bg-amber-100 text-amber-800' : 'bg-emerald-100 text-emerald-800'}`}>
                              {t.requires_approval ? 'Approval Gate' : 'Read-Only'}
                            </span>
                          </div>
                          <p className="mt-1 text-[11px] text-slate-600">{t.description}</p>
                        </div>
                      ))}
                    </div>
                  </section>

                  {/* Advisors & Active Learning (VO-035) */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
                    <h2 className="text-sm font-semibold text-slate-900">Advisors &amp; Active Learning</h2>

                    {/* Agent Eval Arena */}
                    <div className="rounded-xl bg-slate-50 p-3">
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-800">Agent Eval Arena</span>
                        <button
                          onClick={async () => setArenaRes(await api.runEvalArena())}
                          className="rounded-lg bg-slate-900 px-3 py-1 text-[11px] font-semibold text-white hover:bg-slate-800"
                        >
                          Run Suite
                        </button>
                      </div>
                      {arenaRes && (
                        <div className="text-[11px] text-emerald-800">
                          Passed <strong>{arenaRes.passed}/{arenaRes.total_tasks}</strong> · Unauthorized ops: <strong>{arenaRes.unauthorized_operations_executed}</strong>
                        </div>
                      )}
                    </div>

                    {/* Foundation Model Advisor */}
                    <div className="rounded-xl bg-slate-50 p-3 space-y-2">
                      <div className="text-xs font-semibold text-slate-800">Foundation Model Advisor</div>
                      <div className="grid grid-cols-2 gap-2">
                        <select value={modelObj} onChange={(e) => setModelObj(e.target.value as 'speed_first' | 'accuracy_first' | 'memory_constrained')} className="rounded-lg border border-slate-300 bg-white px-2 py-1 text-[11px]">
                          <option value="speed_first">Speed First</option>
                          <option value="accuracy_first">Accuracy First</option>
                          <option value="memory_constrained">Low VRAM</option>
                        </select>
                        <input type="number" value={modelVram} onChange={(e) => setModelVram(Number(e.target.value))} className="rounded-lg border border-slate-300 bg-white px-2 py-1 text-[11px]" title="VRAM GB" />
                      </div>
                      <button
                        onClick={async () => setModelRec(await api.recommendModel(modelObj, modelVram))}
                        className="w-full rounded-lg bg-indigo-600 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-700"
                      >
                        Recommend Model
                      </button>
                      {modelRec && (
                        <div className="text-[11px] text-slate-700">
                          Best fit: <strong className="text-indigo-700">{modelRec.recommended.model_id}</strong> (~{modelRec.recommended.est_vram_gb} GB VRAM)
                        </div>
                      )}
                    </div>

                    {/* Active Learning Queue */}
                    <div className="rounded-xl bg-slate-50 p-3 space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-800">Active Learning Queue</span>
                        <button
                          onClick={async () => {
                            const sample = [
                              { image: 'frame_001.jpg', score: 0.94 },
                              { image: 'frame_002.jpg', score: 0.28 },
                              { image: 'frame_003.jpg', score: 0.51 },
                            ];
                            const res = await api.prioritizeActiveLearning(sample, 3);
                            setAlQueue(res.review_queue);
                          }}
                          className="rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700"
                        >
                          Prioritize
                        </button>
                      </div>
                      {alQueue.length > 0 && (
                        <div className="space-y-1 font-mono text-[11px]">
                          {alQueue.map((q) => (
                            <div key={q.image} className="flex justify-between">
                              <span>{q.image}</span>
                              <span className="font-bold text-rose-600">unc: {q.uncertainty}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </section>
                </div>
              </div>
            )}

            {/* JOBS & ARTIFACT GALLERY */}
            {/* INTEGRATIONS HUB (MinIO/S3, Label Studio, MLflow, SQL) */}
            {tab === 'integrations' && (
              <div className="space-y-6">
                {intStatus && (
                  <div className="flex items-center justify-between rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs font-semibold text-emerald-800">
                    <span>{intStatus}</span>
                    <button onClick={() => setIntStatus(null)} className="underline">Dismiss</button>
                  </div>
                )}

                <div className="grid gap-6 lg:grid-cols-2">
                  {/* MinIO / S3 Object Storage */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">MinIO / S3 Object Storage</h2>
                    <p className="mb-4 text-xs text-slate-500">Browse buckets, download videos/frames into <code className="font-mono">input/</code>, or upload results from <code className="font-mono">output/</code>.</p>
                    <div className="grid gap-3 sm:grid-cols-2">
                      <input value={s3Endpoint} onChange={(e) => setS3Endpoint(e.target.value)} placeholder="Endpoint URL (http://localhost:9000)" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={s3Bucket} onChange={(e) => setS3Bucket(e.target.value)} placeholder="Bucket name" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={s3AccessKey} onChange={(e) => setS3AccessKey(e.target.value)} placeholder="Access Key" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input type="password" value={s3SecretKey} onChange={(e) => setS3SecretKey(e.target.value)} placeholder="Secret Key" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                    </div>
                    <div className="mt-3 flex gap-2">
                      <input value={s3Prefix} onChange={(e) => setS3Prefix(e.target.value)} placeholder="Prefix (optional, e.g., videos/)" className="flex-1 rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.integrationsS3List({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, prefix: s3Prefix });
                            setS3Objects(r.objects);
                            setIntStatus(`Listed ${r.count} object(s) from s3://${r.bucket}`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        List Objects
                      </button>
                    </div>
                    {s3Objects.length > 0 && (
                      <div className="mt-3 max-h-40 space-y-1.5 overflow-y-auto rounded-xl border border-slate-100 bg-slate-50 p-2">
                        {s3Objects.map((o) => (
                          <div key={o.key} className="flex items-center justify-between gap-2 rounded-lg bg-white px-2.5 py-1.5 text-xs">
                            <span className="truncate font-mono text-slate-700">{o.key}</span>
                            <button
                              onClick={async () => {
                                setError(null);
                                try {
                                  const r = await api.integrationsS3Download({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, key: o.key, target_root_alias: 'input' });
                                  setIntStatus(`Downloaded ${r.key} → input/${r.target_relative_path}`);
                                  api.sources(sourceSubdir).then((s) => setSources(s.items)).catch(() => {});
                                } catch (e) { setError(String(e)); }
                              }}
                              className="shrink-0 rounded bg-slate-900 px-2 py-1 text-[11px] font-semibold text-white hover:bg-indigo-600"
                            >
                              Download
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                    <div className="mt-3 flex gap-2">
                      <input value={s3UploadPath} onChange={(e) => setS3UploadPath(e.target.value)} placeholder="Upload file from output/ (e.g., sam2_polygons/label_studio_predictions.json)" className="flex-1 rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs" />
                      <button
                        disabled={!s3UploadPath.trim()}
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.integrationsS3Upload({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, source_root_alias: 'output', source_relative_path: s3UploadPath.trim() });
                            setIntStatus(`Uploaded output/${s3UploadPath.trim()} → s3://${r.bucket}/${r.key}`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50"
                      >
                        Upload
                      </button>
                    </div>
                  </section>

                  {/* Label Studio Direct Push */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">Label Studio Direct Push</h2>
                    <p className="mb-4 text-xs text-slate-500">Push frames + SAM 2 / YOLO polygon &amp; box predictions directly into a Label Studio project.</p>
                    <div className="space-y-3">
                      <div className="grid gap-3 sm:grid-cols-3">
                        <input value={lsUrl} onChange={(e) => setLsUrl(e.target.value)} placeholder="http://localhost:8080" className="sm:col-span-2 rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                        <input type="number" min={1} value={lsProjectId} onChange={(e) => setLsProjectId(Number(e.target.value))} placeholder="Project ID" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      </div>
                      <input type="password" value={lsToken} onChange={(e) => setLsToken(e.target.value)} placeholder="Label Studio API Token" className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={lsPredFile} onChange={(e) => setLsPredFile(e.target.value)} placeholder="Predictions JSON in output/ (e.g., sam2_polygons/label_studio_predictions.json)" className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs" />
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.integrationsLabelStudioPush({ base_url: lsUrl, api_token: lsToken, project_id: lsProjectId, predictions_relative_path: lsPredFile.trim() });
                            setIntStatus(`Pushed ${r.pushed_tasks} task(s) to Label Studio Project #${r.project_id}`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="w-full rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Push Tasks &amp; Polygons to Label Studio
                      </button>
                    </div>
                  </section>

                  {/* MLflow Tracking Server Sync */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">MLflow Tracking Server</h2>
                    <p className="mb-4 text-xs text-slate-500">Sync any tracked Live Inference run (params + latency/FPS/confidence metrics) to an external MLflow server.</p>
                    <div className="space-y-3">
                      <input value={mlfUri} onChange={(e) => setMlfUri(e.target.value)} placeholder="MLflow Tracking URI (http://localhost:5000)" className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={mlfExp} onChange={(e) => setMlfExp(e.target.value)} placeholder="Experiment Name" className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <div className="flex gap-2">
                        <select value={mlfRunId} onChange={(e) => setMlfRunId(e.target.value)} className="flex-1 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs">
                          <option value="">Select a tracked inference run...</option>
                          {infRuns.map((r) => (
                            <option key={r.run_id} value={r.run_id}>{r.run_name || r.run_id} ({r.model_name})</option>
                          ))}
                        </select>
                        <button onClick={() => api.inferenceRuns().then((r) => setInfRuns(r.runs)).catch(() => {})} className="rounded-lg border border-slate-200 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50">
                          Load Runs
                        </button>
                      </div>
                      <button
                        disabled={!mlfRunId}
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.integrationsMlflowPush({ tracking_uri: mlfUri, experiment_name: mlfExp, run_id: mlfRunId });
                            setIntStatus(`Synced to MLflow run ${r.mlflow_run_id} (${r.metrics_logged} metrics, ${r.params_logged} params)`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="w-full rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        Push Run to MLflow
                      </button>
                    </div>
                  </section>

                  {/* SQL Database Connector */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">SQL Database Connector</h2>
                    <p className="mb-4 text-xs text-slate-500">Export frame, QC, and prediction manifests to PostgreSQL, MySQL, or a portable SQLite database.</p>
                    <div className="space-y-3">
                      <input value={intSqlRun} onChange={(e) => setIntSqlRun(e.target.value)} placeholder="Run / Manifest Name" className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={intSqlUrl} onChange={(e) => setIntSqlUrl(e.target.value)} placeholder="SQL URL (optional — leave blank for portable SQLite in output/sql_export)" className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs" />
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.sqlExport({ run_name: intSqlRun.trim() || 'workspace_sync', output_relative_dir: 'sql_export', connection_url: intSqlUrl.trim() || undefined, frame_records: [], qc_findings: [], predictions: [] });
                            setIntStatus(`Exported SQL metadata to ${r.target}`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="w-full rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-600"
                      >
                        Connect &amp; Export to SQL
                      </button>
                    </div>
                  </section>
                </div>
              </div>
            )}

            {/* INTEGRATIONS HUB (MinIO/S3, Label Studio, MLflow, SQL) */}
            {tab === 'integrations' && (
              <div className="space-y-4">
                {intStatus && <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">{intStatus}</div>}
                <div className="grid gap-6 lg:grid-cols-2">
                {/* 1. MinIO / S3 Object Storage */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">MinIO / S3 Object Storage</h2>
                    <p className="text-xs text-slate-500">Browse buckets, download videos/frames into <code className="font-mono">input/</code>, or upload outputs back to S3.</p>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <input value={s3Endpoint} onChange={(e) => setS3Endpoint(e.target.value)} placeholder="Endpoint URL (http://localhost:9000)" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input value={s3Bucket} onChange={(e) => setS3Bucket(e.target.value)} placeholder="Bucket name" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input value={s3AccessKey} onChange={(e) => setS3AccessKey(e.target.value)} placeholder="Access Key" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input type="password" value={s3SecretKey} onChange={(e) => setS3SecretKey(e.target.value)} placeholder="Secret Key" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                  </div>
                  <div className="flex gap-2">
                    <input value={s3Prefix} onChange={(e) => setS3Prefix(e.target.value)} placeholder="Prefix filter (optional)" className="flex-1 rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <button
                      onClick={async () => {
                        setError(null);
                        setIntStatus(null);
                        try {
                          const res = await api.integrationsS3List({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, prefix: s3Prefix });
                          setS3Objects(res.objects);
                          setIntStatus(`Listed ${res.count} object(s) from ${res.bucket}`);
                        } catch (err) {
                          setError(String(err));
                        }
                      }}
                      className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                    >
                      List Objects
                    </button>
                  </div>
                  {s3Objects.length > 0 && (
                    <div className="max-h-44 overflow-auto rounded-xl border border-slate-200 divide-y divide-slate-100 text-xs">
                      {s3Objects.map((o) => (
                        <div key={o.key} className="flex items-center justify-between px-3 py-2">
                          <span className="truncate font-mono text-slate-700">{o.key}</span>
                          <button
                            onClick={async () => {
                              setError(null);
                              try {
                                const res = await api.integrationsS3Download({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, key: o.key, target_root_alias: 'input' });
                                setIntStatus(`Downloaded ${res.key} → input/${res.target_relative_path}`);
                              } catch (err) {
                                setError(String(err));
                              }
                            }}
                            className="ml-2 shrink-0 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-50"
                          >
                            Download to input/
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                  <div className="flex gap-2 border-t border-slate-100 pt-3">
                    <input value={s3UploadPath} onChange={(e) => setS3UploadPath(e.target.value)} placeholder="Relative file in output/ to upload (e.g. sam2_polygons/label_studio_predictions.json)" className="flex-1 rounded-xl border border-slate-200 px-3 py-2 font-mono text-xs" />
                    <button
                      onClick={async () => {
                        if (!s3UploadPath.trim()) return;
                        setError(null);
                        try {
                          const res = await api.integrationsS3Upload({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, source_root_alias: 'output', source_relative_path: s3UploadPath.trim() });
                          setIntStatus(`Uploaded to s3://${res.bucket}/${res.key}`);
                        } catch (err) {
                          setError(String(err));
                        }
                      }}
                      className="rounded-xl border border-slate-200 bg-slate-900 px-3 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                    >
                      Upload to S3
                    </button>
                  </div>
                </section>

                {/* 2. Label Studio Direct Push */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">Label Studio Direct Push</h2>
                    <p className="text-xs text-slate-500">Push frames + SAM 2 polygon predictions straight into your Label Studio project.</p>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <input value={lsUrl} onChange={(e) => setLsUrl(e.target.value)} placeholder="Label Studio URL (http://localhost:8080)" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input type="number" min={1} value={lsProjectId} onChange={(e) => setLsProjectId(Number(e.target.value))} placeholder="Project ID" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                  </div>
                  <input type="password" value={lsToken} onChange={(e) => setLsToken(e.target.value)} placeholder="Label Studio API Token" className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                  <input value={lsPredFile} onChange={(e) => setLsPredFile(e.target.value)} placeholder="Predictions JSON in output/ (e.g. sam2_polygons/label_studio_predictions.json)" className="w-full rounded-xl border border-slate-200 px-3 py-2 font-mono text-xs" />
                  <button
                    onClick={async () => {
                      setError(null);
                      setIntStatus(null);
                      try {
                        const res = await api.integrationsLabelStudioPush({ base_url: lsUrl, api_token: lsToken, project_id: lsProjectId, predictions_relative_path: lsPredFile });
                        setIntStatus(`Pushed ${res.pushed_tasks} task(s) to Label Studio Project #${res.project_id}`);
                      } catch (err) {
                        setError(String(err));
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                  >
                    Push Polygons &amp; Tasks to Label Studio
                  </button>
                </section>

                {/* 3. MLflow Tracking Server */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">MLflow Tracking Server</h2>
                    <p className="text-xs text-slate-500">Sync any tracked Live Inference run (params, latency, FPS, confidence) to an external MLflow server.</p>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <input value={mlfUri} onChange={(e) => setMlfUri(e.target.value)} placeholder="Tracking URI (http://localhost:5000)" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input value={mlfExp} onChange={(e) => setMlfExp(e.target.value)} placeholder="Experiment Name" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                  </div>
                  <select value={mlfRunId || (infRuns[0]?.run_id ?? '')} onChange={(e) => setMlfRunId(e.target.value)} className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs">
                    {infRuns.length === 0 && <option value="">No inference runs logged yet</option>}
                    {infRuns.map((r) => (
                      <option key={r.run_id} value={r.run_id}>
                        {r.run_name || r.run_id} — {r.model_name} ({r.metrics.mean_fps} FPS)
                      </option>
                    ))}
                  </select>
                  <button
                    disabled={!(mlfRunId || infRuns[0]?.run_id)}
                    onClick={async () => {
                      const targetId = mlfRunId || infRuns[0]?.run_id;
                      if (!targetId) return;
                      setError(null);
                      setIntStatus(null);
                      try {
                        const res = await api.integrationsMlflowPush({ tracking_uri: mlfUri, experiment_name: mlfExp, run_id: targetId });
                        setIntStatus(`Synced to MLflow run ${res.mlflow_run_id} (${res.metrics_logged} metrics, ${res.params_logged} params)`);
                      } catch (err) {
                        setError(String(err));
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    Push Run to MLflow
                  </button>
                </section>

                {/* 4. SQL Database Connector */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">SQL Database Connector (PostgreSQL / MySQL / SQLite)</h2>
                    <p className="text-xs text-slate-500">Export frame manifests, QC findings, and inference predictions to a portable SQLite DB or external SQLAlchemy URL.</p>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <input value={intSqlRun} onChange={(e) => setIntSqlRun(e.target.value)} placeholder="Run name" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input value={intSqlUrl} onChange={(e) => setIntSqlUrl(e.target.value)} placeholder="SQL URL (blank = portable SQLite)" className="rounded-xl border border-slate-200 px-3 py-2 font-mono text-xs" />
                  </div>
                  <button onClick={() => setTab('dataset')} className="rounded-xl border border-slate-200 bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800">
                    Open SQL Export in Dataset &amp; QC
                  </button>
                </section>
                </div>
              </div>
            )}

            {tab === 'jobs' && (
              <div className="space-y-4">
                {jobs.length === 0 ? (
                  <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-12 text-center text-sm text-slate-500">No jobs submitted yet.</div>
                ) : (
                  jobs.map((job) => (
                    <div key={job.id} className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                      <div className="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
                        <div className="flex items-center gap-3">
                          {job.status === 'completed' ? <CheckCircle2 className="h-5 w-5 text-emerald-500" /> : job.status === 'failed' ? <XCircle className="h-5 w-5 text-rose-500" /> : <Sparkles className="h-5 w-5 text-indigo-500" />}
                          <div>
                            <div className="flex items-center gap-2">
                              <span className="text-sm font-bold text-slate-900">{job.operation}</span>
                              <StatusBadge status={job.status} />
                              <span className="font-mono text-xs text-slate-400">{job.id.slice(0, 8)}</span>
                            </div>
                            {job.result && (
                              <div className="mt-1 flex flex-wrap gap-4 text-xs text-slate-500 tabular-nums">
                                {job.result.total_frames_extracted !== undefined && <span>Frames: <strong className="text-slate-800">{job.result.total_frames_extracted}</strong></span>}
                                {job.result.total_images_processed !== undefined && <span>Images: <strong className="text-slate-800">{job.result.total_images_processed}</strong></span>}
                                <span>Elapsed: <strong className="text-slate-800">{job.result.elapsed_seconds}s</strong></span>
                                <span>Output: <code className="font-mono text-slate-700">{job.result.output_relative_dir}</code></span>
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="flex items-center gap-2">
                          {job.status === 'completed' && (
                            <button
                              onClick={async () => {
                                if (expandedJob?.id === job.id) setExpandedJob(null);
                                else {
                                  const art = await api.jobArtifacts(job.id);
                                  setExpandedJob({ id: job.id, images: art.images, manifests: art.manifests });
                                }
                              }}
                              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-50"
                            >
                              {expandedJob?.id === job.id ? 'Hide Gallery' : 'Inspect Output'}
                            </button>
                          )}
                          {(job.status === 'queued' || job.status === 'running') && (
                            <button onClick={() => api.cancelJob(job.id).then(() => api.jobs().then((j) => setJobs(j.items)))} className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">Cancel</button>
                          )}
                          {(job.status === 'failed' || job.status === 'cancelled' || job.status === 'interrupted') && (
                            <button onClick={() => api.retryJob(job.id).then(() => api.jobs().then((j) => setJobs(j.items)))} className="inline-flex items-center gap-1 rounded-lg bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100">
                              <RotateCcw className="h-3.5 w-3.5" /> Retry
                            </button>
                          )}
                        </div>
                      </div>

                      {expandedJob?.id === job.id && (
                        <div className="border-t border-slate-100 bg-slate-50/70 px-6 py-5">
                          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-slate-700">Output Artifacts ({expandedJob.images.length} images)</span>
                            <div className="flex flex-wrap gap-2">
                              {expandedJob.manifests.map((m) => (
                                <a key={m} href={`/api/v1/jobs/${job.id}/files/${m}`} download className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1 text-xs font-semibold text-slate-700 shadow-2xs hover:bg-slate-50">
                                  <Download className="h-3.5 w-3.5 text-indigo-600" /> {m}
                                </a>
                              ))}
                            </div>
                          </div>
                          <div className="grid grid-cols-3 gap-3 sm:grid-cols-6">
                            {expandedJob.images.slice(0, 12).map((img) => (
                              <a key={img} href={`/api/v1/jobs/${job.id}/files/${img}`} target="_blank" rel="noreferrer" className="group overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
                                <img src={`/api/v1/jobs/${job.id}/files/${img}`} alt={img} loading="lazy" className="aspect-video w-full object-cover transition group-hover:scale-105" />
                                <div className="truncate px-2 py-1 text-[10px] font-medium text-slate-600">{img.split('/').pop()}</div>
                              </a>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  ))
                )}
              </div>
            )}
          </div>
        </main>
      </div>

      {/* Global Persistent Copilot Chat Drawer (Available on Every Tab) */}
      {chatDrawerOpen && (
        <aside className="flex w-96 shrink-0 flex-col border-l border-slate-200 bg-white shadow-xl">
          <div className="flex items-center justify-between border-b border-slate-100 px-5 py-4">
            <div>
              <div className="text-sm font-bold text-slate-900">VisionOps Agent</div>
              <div className="text-[11px] text-slate-500">
                Active tab: <strong className="text-indigo-700">{tabTitles[tab].title}</strong> · {llmModel}
              </div>
            </div>
            <button onClick={() => setChatDrawerOpen(false)} className="rounded-lg px-2 py-1 text-xs font-semibold text-slate-500 hover:bg-slate-100">
              ✕
            </button>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto p-5">
            <div className="rounded-xl bg-slate-50 p-3 text-xs text-slate-600">
              Loaded context: <strong>{selected.length}</strong> video(s), <strong>{selectedImages.length}</strong> image(s). Type what you want to do in plain English.
            </div>

            {copilotPlan && (
              <div className="rounded-xl border border-indigo-200 bg-indigo-50/40 p-3.5 text-xs">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-bold text-indigo-950">Proposed MCP Plan</span>
                  <button
                    onClick={async () => {
                      const res = await api.agentExecute(copilotPlan.id, true);
                      setCopilotDispatched(res.dispatched);
                      setJobs((await api.jobs()).items);
                    }}
                    className="rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700"
                  >
                    Approve &amp; Run
                  </button>
                </div>
                <div className="space-y-1.5 font-mono text-[11px]">
                  {copilotPlan.steps.map((s, idx) => (
                    <div key={idx} className="rounded bg-white p-2 ring-1 ring-slate-200">
                      <div className="font-bold text-slate-900">{idx + 1}. {s.tool}</div>
                      <div className="mt-0.5 break-all text-[10px] text-slate-500">{JSON.stringify(s.arguments)}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {copilotDispatched.length > 0 && (
              <div className="rounded-xl bg-emerald-50 p-3 text-xs text-emerald-900">
                <div className="mb-1 font-bold">Executed via MCP:</div>
                {copilotDispatched.map((d, i) => (
                  <div key={i} className="font-mono text-[11px]">
                    • {d.tool}: {d.status} {d.job_id ? `(${d.job_id.slice(0, 8)})` : ''}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="border-t border-slate-100 p-4">
            <textarea
              rows={2}
              value={copilotPrompt}
              onChange={(e) => setCopilotPrompt(e.target.value)}
              placeholder="e.g. Extract frames at 2 fps and run dataset QC..."
              className="w-full rounded-xl border border-slate-300 p-2.5 text-xs"
            />
            <button
              onClick={async () => {
                setCopilotDispatched([]);
                setCopilotPlan(await api.agentPlan({ prompt: copilotPrompt, provider: llmProvider, model: llmModel, endpoint: llmEndpoint, selected_videos: selected }));
              }}
              className="mt-2 w-full rounded-xl bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
            >
              Plan with Agent
            </button>
          </div>
        </aside>
      )}
    </div>
  );
}
