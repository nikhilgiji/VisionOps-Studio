import { useEffect, useState } from 'react';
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

type Tab = 'dashboard' | 'extract' | 'image' | 'dataset' | 'pipelines' | 'segmentation' | 'conversion' | 'jobs';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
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
  const [sourceSubdir, setSourceSubdir] = useState<string>('');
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

  // Presets
  const [presets, setPresets] = useState<{ id: string; name: string; operation: string; config: Record<string, unknown>; is_builtin: boolean }[]>([]);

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

  // Dataset & QC
  const [splitOutDir, setSplitOutDir] = useState<string>('dataset_split_01');
  const [splitResult, setSplitResult] = useState<{ counts: { train: number; val: number; test: number }; group_count: number | null } | null>(null);
  const [qcResult, setQcResult] = useState<{
    summary: { total_images: number; ok_count: number; flagged_count: number; corrupt_count: number; duplicate_count: number; blurry_count: number };
  } | null>(null);

  // Pipelines & File Manager
  const [pipeOutDir, setPipeOutDir] = useState<string>('pipeline_run_01');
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
  const [lsExportPreview, setLsExportPreview] = useState<string | null>(null);
  const [convCaps, setConvCaps] = useState<Record<string, boolean> | null>(null);

  // Jobs
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [expandedJob, setExpandedJob] = useState<{ id: string; images: string[]; manifests: string[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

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
    if (tab === 'conversion') api.conversionCapabilities().then((res) => setConvCaps(res.capabilities)).catch(() => {});
  }, [tab, imgRoot]);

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
        { id: 'segmentation', title: 'Segmentation', icon: Scan },
        { id: 'conversion', title: 'Conversion Studio', icon: Wrench },
      ],
    },
    {
      label: 'Operations',
      items: [{ id: 'jobs', title: 'Jobs & Gallery', icon: Activity, badge: String(jobs.length) }],
    },
  ];

  const tabTitles: Record<Tab, { title: string; subtitle: string }> = {
    dashboard: { title: 'Workspace Overview', subtitle: 'Monitor storage roots, launch workflows, and inspect recent durable jobs.' },
    extract: { title: 'Video Studio', subtitle: 'Deterministic frame extraction with FFmpeg, safe naming, and atomic manifests.' },
    image: { title: 'Image Studio', subtitle: 'Visual batch image transforms with exact inverse-coordinate provenance.' },
    dataset: { title: 'Dataset Builder & QC', subtitle: 'Source-grouped train/val/test splits and automated corruption/duplicate/blur checks.' },
    pipelines: { title: 'Pipelines & Safe File Manager', subtitle: 'Chain multi-stage workflows or execute collision-checked batch renames.' },
    segmentation: { title: 'Segmentation & Label Studio Export', subtitle: 'Inference-only model registry and normalized polygonlabels prediction export.' },
    conversion: { title: 'Conversion Studio', subtitle: 'PyTorch → ONNX → TensorRT runtime qualification and parity verification.' },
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
            <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" /> Root-Scoped Safe I/O
            </span>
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

            {/* VIDEO STUDIO — 2-COLUMN ENTERPRISE LAYOUT */}
            {tab === 'extract' && (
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
                        <input type="text" value={outputDir} onChange={(e) => setOutputDir(e.target.value)} className="w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-sm" />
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

            {/* IMAGE STUDIO — VISUAL THUMBNAIL GRID + RIGHT INSPECTOR */}
            {tab === 'image' && (
              <div className="grid gap-6 lg:grid-cols-12">
                <div className="lg:col-span-7">
                  <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-5 py-4">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-900">Visual Asset Grid</h2>
                        <p className="text-xs text-slate-500">Click thumbnails to select ({selectedImages.length} of {imageEntries.length})</p>
                      </div>
                      <div className="flex items-center gap-2">
                        <select value={imgRoot} onChange={(e) => setImgRoot(e.target.value as 'output' | 'input')} className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700">
                          <option value="output">Root: output</option>
                          <option value="input">Root: input</option>
                        </select>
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
                        <input type="text" value={imgOutputDir} onChange={(e) => setImgOutputDir(e.target.value)} className="w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-sm" />
                      </div>
                      <button
                        onClick={handleSubmitImage}
                        disabled={submitting || selectedImages.length === 0}
                        className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-50"
                      >
                        <Play className="h-4 w-4" /> Transform {selectedImages.length} Image{selectedImages.length === 1 ? '' : 's'}
                      </button>
                    </div>
                  </section>
                </div>
              </div>
            )}

            {/* DATASET & QC */}
            {tab === 'dataset' && (
              <div className="grid gap-6 sm:grid-cols-2">
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <h2 className="text-sm font-semibold text-slate-900">Source-Grouped Split (70 / 20 / 10)</h2>
                  <p className="mt-1 mb-4 text-xs text-slate-500">Zero-copy manifest split on {selectedImages.length} images from <code className="font-mono">{imgRoot}</code>.</p>
                  <div className="flex gap-2">
                    <input type="text" value={splitOutDir} onChange={(e) => setSplitOutDir(e.target.value)} className="w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-sm" />
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        try {
                          setSplitResult(await api.datasetSplit({ input_root_alias: imgRoot, output_root_alias: 'output', output_relative_dir: splitOutDir, relative_paths: selectedImages, train_ratio: 0.7, val_ratio: 0.2, test_ratio: 0.1, seed: 42, group_by_source: true }));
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
                  <h2 className="text-sm font-semibold text-slate-900">Dataset Quality Control (QC)</h2>
                  <p className="mt-1 mb-4 text-xs text-slate-500">Detects unreadable files, exact SHA-256 duplicates, and low-sharpness frames.</p>
                  <button
                    disabled={selectedImages.length === 0}
                    onClick={async () => {
                      setError(null);
                      try {
                        setQcResult(await api.datasetQC({ input_root_alias: imgRoot, relative_paths: selectedImages, blur_threshold: 15.0, save_report_dir: 'qc_report_latest' }));
                      } catch (e) { setError(e instanceof Error ? e.message : 'QC failed'); }
                    }}
                    className="rounded-xl bg-slate-900 px-5 py-2.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
                  >
                    Run Full QC Scan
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
            )}

            {/* PIPELINES & FILE MANAGER */}
            {tab === 'pipelines' && (
              <div className="space-y-6">
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <h2 className="text-sm font-semibold text-slate-900">4-Stage Sequential Pipeline</h2>
                  <p className="mt-1 mb-4 text-xs text-slate-500">Extract Frames → Letterbox 640×640 → Dataset QC → Source-Grouped Split</p>
                  <div className="flex flex-wrap items-center gap-3">
                    <input type="text" value={pipeOutDir} onChange={(e) => setPipeOutDir(e.target.value)} className="rounded-xl border border-slate-300 px-3 py-2 font-mono text-sm" />
                    <button
                      disabled={pipeRunning || !selected[0]}
                      onClick={async () => {
                        setPipeRunning(true);
                        setError(null);
                        try {
                          setPipeResult(await api.runPipeline({ name: 'industrial_prep_v1', input_root_alias: 'input', source_video_path: selected[0], output_root_alias: 'output', output_relative_dir: pipeOutDir, stages: [{ operation: 'video.extract', params: { mode: 'every_nth', every_nth: 10 } }, { operation: 'image.transform', params: { resize_mode: 'letterbox', width: 640, height: 640 } }, { operation: 'dataset.qc', params: { blur_threshold: 15.0 } }, { operation: 'dataset.split', params: { train_ratio: 0.7, val_ratio: 0.2, test_ratio: 0.1 } }] }));
                        } catch (e) { setError(e instanceof Error ? e.message : 'Pipeline failed'); } finally { setPipeRunning(false); }
                      }}
                      className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                    >
                      <Play className="h-4 w-4" /> {pipeRunning ? 'Running Pipeline...' : 'Run 4-Stage Pipeline'}
                    </button>
                  </div>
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
                  <div className="mb-4 flex items-center justify-between">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Label Studio Prediction Export</h2>
                      <p className="text-xs text-slate-500">Generates normalized [0, 100] polygonlabels JSON compatible with Label Studio import.</p>
                    </div>
                    <button
                      onClick={async () => {
                        const res = await api.exportLabelStudio({
                          model_version: 'sam2-hiera-large',
                          tasks: [{ image_url: '/data/local-files/?d=output/sample.jpg', original_width: 640, original_height: 360, predictions: [{ label: 'Object', points_xy: [[64, 36], [320, 36], [320, 180], [64, 180]], score: 0.94 }] }],
                        });
                        setLsExportPreview(JSON.stringify(res.label_studio_json, null, 2));
                      }}
                      className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                    >
                      Generate Sample Export
                    </button>
                  </div>
                  {lsExportPreview && <pre className="max-h-72 overflow-auto rounded-xl bg-slate-950 p-4 text-xs text-emerald-300">{lsExportPreview}</pre>}
                </section>
              </div>
            )}

            {/* CONVERSION STUDIO */}
            {tab === 'conversion' && (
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
            )}

            {/* JOBS & ARTIFACT GALLERY */}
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
    </div>
  );
}
