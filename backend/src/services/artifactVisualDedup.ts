import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import readline from 'readline';
import { spawn, ChildProcessWithoutNullStreams } from 'child_process';
import { ArtifactModel } from '../models/Artifact.js';
import { pgPool } from '../db/postgres.js';
import { cacheDelPattern } from './redis.js';

export interface ArtifactVisualFingerprint {
  sha256: string;
  dhash: string;
  phash: string;
  hsvHist: number[];
  clipEmbedding: number[];
  embeddingDim: number;
  isolatedForeground?: boolean;
  sourceImageUrl?: string;
  updatedAt?: string;
}

export interface DuplicateMatchItem {
  artifactId: string;
  code: string;
  name: string;
  period: string;
  category: string;
  roomCode?: string;
  thumbnailUrl: string;
  model3dUrl?: string;
  matchLevel: 'exact' | 'high' | 'similar';
  similarityPct: number;
  metrics: {
    sha256Match: boolean;
    clipPct: number;
    dhashPct: number;
    phashPct: number;
    hsvPct: number;
  };
  reasons: string[];
}

export interface DuplicateCheckResult {
  checked: boolean;
  hasDuplicate: boolean;
  hasSimilar: boolean;
  totalCatalogCount: number;
  indexedCatalogCount: number;
  timingMs: number;
  fingerprintSummary: {
    sha256Short: string;
    dhash: string;
    phash: string;
    embeddingDim: number;
    isolatedForeground: boolean;
  };
  matches: DuplicateMatchItem[];
  probeFingerprint?: ArtifactVisualFingerprint;
}

const ARTIFACTS_UPLOAD_DIR = path.join(process.cwd(), 'public', 'uploads', 'artifacts');

function resolvePythonBin(): string {
  return (
    process.env.PYTHON_PATH ||
    (process.platform === 'win32'
      ? 'C:\\Users\\HUYNH TAN LOC\\AppData\\Local\\Programs\\Python\\Python312\\python.exe'
      : 'python3')
  );
}

function resolveFingerprintScript(): string {
  const candidates = [
    process.env.VISUAL_FINGERPRINT_SCRIPT,
    path.join(process.cwd(), 'stitching_worker', 'artifact_visual_fingerprint.py'),
    path.join(process.cwd(), '..', 'stitching_worker', 'artifact_visual_fingerprint.py'),
    '/app/stitching_worker/artifact_visual_fingerprint.py'
  ].filter(Boolean) as string[];
  return candidates.find((p) => fs.existsSync(p)) || candidates[0];
}

// ============================================================================
// PERSISTENT PYTHON WORKER DAEMON (Giữ model Rembg + CLIP ONNX trong RAM)
// ============================================================================
interface PendingTask {
  reqId: number;
  resolve: (val: any) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout;
}

class VisualFingerprintDaemon {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private readyPromise: Promise<void> | null = null;
  private pending = new Map<number, PendingTask>();
  private nextReqId = 1;
  private queue: Promise<void> = Promise.resolve();

  private ensureStarted(): Promise<void> {
    if (this.proc && !this.proc.killed && this.readyPromise) {
      return this.readyPromise;
    }

    const scriptPath = resolveFingerprintScript();
    if (!fs.existsSync(scriptPath)) {
      return Promise.reject(new Error(`Không tìm thấy script AI fingerprint: ${scriptPath}`));
    }

    const pythonBin = resolvePythonBin();
    const proc = spawn(pythonBin, [scriptPath, '--serve'], {
      stdio: ['pipe', 'pipe', 'pipe']
    });
    this.proc = proc;

    this.readyPromise = new Promise<void>((resolveReady, rejectReady) => {
      let settled = false;
      const startTimeout = setTimeout(() => {
        if (!settled) {
          settled = true;
          rejectReady(new Error('Python visual fingerprint daemon khởi động quá thời gian'));
        }
      }, 45000);

      const rl = readline.createInterface({ input: proc.stdout });
      rl.on('line', (line) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        try {
          const msg = JSON.parse(trimmed);
          if (msg.ready && !settled) {
            settled = true;
            clearTimeout(startTimeout);
            resolveReady();
            return;
          }
          if (msg.reqId && this.pending.has(msg.reqId)) {
            const task = this.pending.get(msg.reqId)!;
            this.pending.delete(msg.reqId);
            clearTimeout(task.timer);
            if (msg.success) {
              task.resolve(msg);
            } else {
              task.reject(new Error(msg.error || 'Lỗi trích xuất đặc trưng hình ảnh'));
            }
          }
        } catch {
          // Bỏ qua log không phải JSON nếu có
        }
      });

      proc.stderr.on('data', (d) => {
        const txt = d.toString().trim();
        if (txt) console.log(`  [py-dedup] ${txt}`);
      });

      proc.on('close', (code) => {
        clearTimeout(startTimeout);
        this.proc = null;
        this.readyPromise = null;
        if (!settled) {
          settled = true;
          rejectReady(new Error(`Python daemon thoát sớm (code=${code})`));
        }
        for (const [, task] of this.pending) {
          clearTimeout(task.timer);
          task.reject(new Error(`Python daemon đã đóng (code=${code})`));
        }
        this.pending.clear();
      });

      proc.on('error', (err) => {
        clearTimeout(startTimeout);
        this.proc = null;
        this.readyPromise = null;
        if (!settled) {
          settled = true;
          rejectReady(err);
        }
      });
    });

    return this.readyPromise;
  }

  public run(imagePath: string, timeoutMs = 45000): Promise<ArtifactVisualFingerprint & { timingMs: number }> {
    const taskPromise = this.queue.then(async () => {
      await this.ensureStarted();
      if (!this.proc || !this.proc.stdin.writable) {
        throw new Error('Python visual fingerprint stdin không khả dụng');
      }
      const reqId = this.nextReqId++;
      return await new Promise<any>((resolve, reject) => {
        const timer = setTimeout(() => {
          this.pending.delete(reqId);
          reject(new Error('Hết thời gian trích xuất vector AI cho ảnh'));
        }, timeoutMs);

        this.pending.set(reqId, { reqId, resolve, reject, timer });
        this.proc!.stdin.write(JSON.stringify({ reqId, path: imagePath }) + '\n');
      });
    });

    // Giữ hàng đợi luôn tiếp tục kể cả khi một ảnh gặp lỗi
    this.queue = taskPromise.then(
      () => undefined,
      () => undefined
    );
    return taskPromise;
  }
}

const daemon = new VisualFingerprintDaemon();

// ============================================================================
// PHÂN GIẢI ĐƯỜNG DẪN ẢNH CỤC BỘ / TẢI TẠM URL TỪ XA
// ============================================================================
export async function resolveImageToLocalTempOrPath(imageUrl: string): Promise<{
  localPath: string;
  isTemp: boolean;
}> {
  if (!imageUrl || typeof imageUrl !== 'string') {
    throw new Error('Thiếu đường dẫn ảnh');
  }
  const trimmed = imageUrl.trim();

  if (trimmed.startsWith('data:image/')) {
    const matches = trimmed.match(/^data:([A-Za-z-+\/]+);base64,(.+)$/);
    if (!matches || matches.length !== 3) {
      throw new Error('Định dạng ảnh base64 không hợp lệ');
    }
    const ext = matches[1].includes('png') ? '.png' : '.jpg';
    fs.mkdirSync(ARTIFACTS_UPLOAD_DIR, { recursive: true });
    const tempPath = path.join(ARTIFACTS_UPLOAD_DIR, `temp_fp_${Date.now()}_${crypto.randomBytes(3).toString('hex')}${ext}`);
    fs.writeFileSync(tempPath, Buffer.from(matches[2], 'base64'));
    return { localPath: tempPath, isTemp: true };
  }

  let pathname = trimmed;
  if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
    try {
      pathname = new URL(trimmed).pathname;
    } catch {}
  }

  const cleanRel = decodeURIComponent(pathname).replace(/^\/?uploads\//, '').replace(/^\//, '');
  const filename = path.basename(cleanRel);
  const candidates = [
    path.isAbsolute(trimmed) ? trimmed : '',
    path.join(process.cwd(), 'public', 'uploads', cleanRel),
    path.join(process.cwd(), 'backend', 'public', 'uploads', cleanRel),
    path.join(ARTIFACTS_UPLOAD_DIR, filename),
    path.join(process.cwd(), 'public', 'uploads', filename),
    path.join(process.cwd(), 'backend', 'public', 'uploads', filename),
    path.join(process.cwd(), 'public', cleanRel),
    path.join(process.cwd(), 'backend', 'public', cleanRel)
  ].filter(Boolean);

  for (const cand of candidates) {
    if (fs.existsSync(cand) && fs.statSync(cand).isFile()) {
      return { localPath: cand, isTemp: false };
    }
  }

  if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
    const resp = await fetch(trimmed, { signal: AbortSignal.timeout(15000) });
    if (!resp.ok) {
      throw new Error(`Không thể tải ảnh từ URL (${resp.status})`);
    }
    const buf = Buffer.from(await resp.arrayBuffer());
    const ext = path.extname(filename) || '.jpg';
    fs.mkdirSync(ARTIFACTS_UPLOAD_DIR, { recursive: true });
    const tempPath = path.join(ARTIFACTS_UPLOAD_DIR, `temp_fp_${Date.now()}_${crypto.randomBytes(3).toString('hex')}${ext}`);
    fs.writeFileSync(tempPath, buf);
    return { localPath: tempPath, isTemp: true };
  }

  throw new Error(`Không tìm thấy file ảnh trên máy chủ: ${trimmed}`);
}

const recentProbeCache = new Map<string, { fp: ArtifactVisualFingerprint; expiresAt: number }>();

export async function extractVisualFingerprint(imageUrl: string): Promise<ArtifactVisualFingerprint & { timingMs: number }> {
  const cacheKey = imageUrl.trim();
  const cached = recentProbeCache.get(cacheKey);
  if (cached && cached.expiresAt > Date.now()) {
    return { ...cached.fp, timingMs: 0 };
  }

  const { localPath, isTemp } = await resolveImageToLocalTempOrPath(imageUrl);
  try {
    const res = await daemon.run(localPath);
    const fp: ArtifactVisualFingerprint = {
      sha256: String(res.sha256 || ''),
      dhash: String(res.dhash || ''),
      phash: String(res.phash || ''),
      hsvHist: Array.isArray(res.hsvHist) ? res.hsvHist : [],
      clipEmbedding: Array.isArray(res.clipEmbedding) ? res.clipEmbedding : [],
      embeddingDim: Number(res.embeddingDim || (res.clipEmbedding?.length || 0)),
      isolatedForeground: Boolean(res.isolatedForeground),
      sourceImageUrl: imageUrl,
      updatedAt: new Date().toISOString()
    };
    if (!imageUrl.startsWith('data:image/')) {
      if (recentProbeCache.size > 30) {
        const firstKey = recentProbeCache.keys().next().value;
        if (firstKey) recentProbeCache.delete(firstKey);
      }
      recentProbeCache.set(cacheKey, { fp, expiresAt: Date.now() + 15 * 60 * 1000 });
    }
    return {
      ...fp,
      timingMs: Number(res.timingMs || 0)
    };
  } finally {
    if (isTemp && fs.existsSync(localPath)) {
      try { fs.unlinkSync(localPath); } catch {}
    }
  }
}

// ============================================================================
// TOÁN HỌC SO KHỚP VECTOR & PERCEPTUAL HASH
// ============================================================================
function hammingSimilarity(hexA?: string, hexB?: string): number {
  if (!hexA || !hexB || hexA.length !== hexB.length) return 0;
  try {
    let diff = BigInt('0x' + hexA) ^ BigInt('0x' + hexB);
    let dist = 0;
    while (diff > 0n) {
      dist += Number(diff & 1n);
      diff >>= 1n;
    }
    return Math.max(0, 1 - dist / (hexA.length * 4));
  } catch {
    return 0;
  }
}

function cosineSimilarity(vecA?: number[], vecB?: number[]): number {
  if (!Array.isArray(vecA) || !Array.isArray(vecB) || vecA.length === 0 || vecA.length !== vecB.length) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < vecA.length; i++) {
    const a = Number(vecA[i]) || 0;
    const b = Number(vecB[i]) || 0;
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom <= 1e-12) return 0;
  return Math.max(0, Math.min(1, dot / denom));
}

export function evaluateFingerprintMatch(
  probe: ArtifactVisualFingerprint,
  target: ArtifactVisualFingerprint
): {
  matched: boolean;
  matchLevel: 'exact' | 'high' | 'similar';
  similarityPct: number;
  metrics: DuplicateMatchItem['metrics'];
  reasons: string[];
} | null {
  const sha256Match = Boolean(probe.sha256 && target.sha256 && probe.sha256 === target.sha256);
  const clipSim = cosineSimilarity(probe.clipEmbedding, target.clipEmbedding);
  const dhashSim = hammingSimilarity(probe.dhash, target.dhash);
  const phashSim = hammingSimilarity(probe.phash, target.phash);
  const hsvSim = cosineSimilarity(probe.hsvHist, target.hsvHist);

  const metrics: DuplicateMatchItem['metrics'] = {
    sha256Match,
    clipPct: Number((clipSim * 100).toFixed(1)),
    dhashPct: Number((dhashSim * 100).toFixed(1)),
    phashPct: Number((phashSim * 100).toFixed(1)),
    hsvPct: Number((hsvSim * 100).toFixed(1))
  };

  const reasons: string[] = [];
  if (sha256Match) {
    reasons.push('Trùng khớp tuyệt đối mã băm tệp gốc (SHA-256 100%)');
    return { matched: true, matchLevel: 'exact', similarityPct: 100, metrics, reasons };
  }

  const maxHash = Math.max(dhashSim, phashSim);

  // Tầng 1: Cùng hình ảnh nhưng bị đổi tên, nén lại, đổi độ phân giải hoặc chụp lại gần như y hệt
  if (
    (dhashSim >= 0.92 && phashSim >= 0.90 && clipSim >= 0.93) ||
    (clipSim >= 0.97 && maxHash >= 0.88)
  ) {
    const pct = Math.min(99.9, Math.max(96, Number(((0.55 * clipSim + 0.45 * maxHash) * 100).toFixed(1))));
    reasons.push(`Cấu trúc băm ảnh dHash/pHash trùng khớp ${(maxHash * 100).toFixed(1)}% (nghi vấn ảnh sao chép/nén lại)`);
    reasons.push(`Đặc trưng ngữ nghĩa AI CLIP ViT-B/32 khớp ${metrics.clipPct}%`);
    return { matched: true, matchLevel: 'exact', similarityPct: pct, metrics, reasons };
  }

  // Tầng 2: Cùng cổ vật chụp lại góc gần tương đồng hoặc crop nhẹ / đổi sáng (ngưỡng chặt tránh nhầm cổ vật cùng loại)
  const isHighVisual =
    (clipSim >= 0.945 && maxHash >= 0.85 && hsvSim >= 0.80) ||
    (dhashSim >= 0.90 && phashSim >= 0.86 && clipSim >= 0.88);

  if (isHighVisual) {
    const weighted = 0.62 * clipSim + 0.24 * maxHash + 0.14 * hsvSim;
    const pct = Math.min(97.5, Number((weighted * 100).toFixed(1)));
    reasons.push(`AI CLIP 512 chiều nhận diện cùng cổ vật (${metrics.clipPct}%)`);
    if (maxHash >= 0.82) reasons.push(`Cấu trúc đường nét (dHash/pHash) khớp ${(maxHash * 100).toFixed(1)}%`);
    if (hsvSim >= 0.72) reasons.push(`Phân bố màu sắc chất liệu (HSV) khớp ${metrics.hsvPct}%`);
    return { matched: true, matchLevel: 'high', similarityPct: pct, metrics, reasons };
  }

  // Tầng 3: Ngoại hình tương đồng cao — cảnh báo nhẹ cho Admin đối chiếu (không chặn HTTP 409)
  const isSimilar =
    (clipSim >= 0.905 && hsvSim >= 0.72) ||
    (clipSim >= 0.86 && maxHash >= 0.84);

  if (isSimilar) {
    const weighted = 0.62 * clipSim + 0.24 * maxHash + 0.14 * hsvSim;
    const pct = Math.min(89.9, Number((weighted * 100).toFixed(1)));
    reasons.push(`Ngoại hình & dáng cổ vật tương đồng cao qua AI CLIP (${metrics.clipPct}%)`);
    if (hsvSim >= 0.70) reasons.push(`Tương đồng tông màu men/chất liệu (${metrics.hsvPct}%)`);
    return { matched: true, matchLevel: 'similar', similarityPct: pct, metrics, reasons };
  }

  return null;
}

// ============================================================================
// ĐỒNG BỘ & LƯU VECTOR FINGERPRINT VÀO CẢ MONGODB + POSTGRESQL
// ============================================================================
interface CatalogRecord {
  id: string;
  code: string;
  name: string;
  period: string;
  category: string;
  roomCode?: string;
  thumbnailUrl: string;
  originalPhotoUrl: string;
  images: string[];
  model3dUrl?: string;
  visualFingerprint?: Partial<ArtifactVisualFingerprint>;
}

function parseJsonField<T>(val: any, fallback: T): T {
  if (!val) return fallback;
  if (typeof val === 'string') {
    try { return JSON.parse(val) as T; } catch { return fallback; }
  }
  return val as T;
}

function pickPrimaryImageUrl(art: { originalPhotoUrl?: string; images?: string[]; thumbnailUrl?: string }): string {
  if (art.originalPhotoUrl && !art.originalPhotoUrl.includes('isolated_')) return art.originalPhotoUrl;
  if (Array.isArray(art.images)) {
    const raw = art.images.find((u) => u && typeof u === 'string' && !u.includes('isolated_'));
    if (raw) return raw;
    if (art.images[0]) return art.images[0];
  }
  return art.originalPhotoUrl || art.thumbnailUrl || '';
}

async function loadUnifiedCatalog(): Promise<CatalogRecord[]> {
  const byKey = new Map<string, CatalogRecord>();

  try {
    const pgRes = await pgPool.query(`
      SELECT id, code, name, period, category, room_code as "roomCode",
             thumbnail_url as "thumbnailUrl", original_photo_url as "originalPhotoUrl",
             images, model_3d_url as "model3dUrl", visual_fingerprint as "visualFingerprint"
      FROM artifacts;
    `);
    for (const row of pgRes.rows) {
      const codeKey = String(row.code || row.id).toUpperCase();
      byKey.set(codeKey, {
        id: String(row.id),
        code: String(row.code || ''),
        name: String(row.name || ''),
        period: String(row.period || ''),
        category: String(row.category || ''),
        roomCode: row.roomCode || '',
        thumbnailUrl: row.thumbnailUrl || '',
        originalPhotoUrl: row.originalPhotoUrl || '',
        images: parseJsonField<string[]>(row.images, []),
        model3dUrl: row.model3dUrl || '',
        visualFingerprint: parseJsonField<Partial<ArtifactVisualFingerprint>>(row.visualFingerprint, {})
      });
    }
  } catch (pgErr: any) {
    console.warn('[VisualDedup PG Load Warning]:', pgErr.message);
  }

  try {
    const mongoDocs = await ArtifactModel.find({}, {
      id: 1, code: 1, name: 1, period: 1, category: 1, roomCode: 1,
      thumbnailUrl: 1, originalPhotoUrl: 1, images: 1, model3dUrl: 1, visualFingerprint: 1
    }).lean();
    for (const doc of mongoDocs as any[]) {
      const codeKey = String(doc.code || doc.id || doc._id).toUpperCase();
      const existing = byKey.get(codeKey);
      const mongoFp = doc.visualFingerprint && Array.isArray(doc.visualFingerprint.clipEmbedding) && doc.visualFingerprint.clipEmbedding.length > 0
        ? doc.visualFingerprint
        : undefined;
      if (!existing) {
        byKey.set(codeKey, {
          id: String(doc.id || doc._id),
          code: String(doc.code || ''),
          name: String(doc.name || ''),
          period: String(doc.period || ''),
          category: String(doc.category || ''),
          roomCode: doc.roomCode || '',
          thumbnailUrl: doc.thumbnailUrl || '',
          originalPhotoUrl: doc.originalPhotoUrl || '',
          images: Array.isArray(doc.images) ? doc.images : [],
          model3dUrl: doc.model3dUrl || '',
          visualFingerprint: mongoFp || {}
        });
      } else if (mongoFp && (!existing.visualFingerprint?.clipEmbedding || existing.visualFingerprint.clipEmbedding.length === 0)) {
        existing.visualFingerprint = mongoFp;
      }
    }
  } catch (mErr: any) {
    console.warn('[VisualDedup Mongo Load Warning]:', mErr.message);
  }

  return Array.from(byKey.values());
}

async function saveFingerprintToDatabases(artifactId: string, code: string, fp: ArtifactVisualFingerprint): Promise<void> {
  try {
    await ArtifactModel.updateOne(
      { $or: [{ id: artifactId }, ...(code ? [{ code }] : [])] },
      { $set: { visualFingerprint: fp } }
    );
  } catch {}
  try {
    await pgPool.query(
      'UPDATE artifacts SET visual_fingerprint = $1::jsonb WHERE id = $2 OR code = $3 OR mongo_id = $2',
      [JSON.stringify(fp), artifactId, code]
    );
  } catch {}
}

export async function indexArtifactVisualFingerprint(artifactId: string, code: string, imageUrl: string): Promise<ArtifactVisualFingerprint | null> {
  if (!imageUrl) return null;
  try {
    const fp = await extractVisualFingerprint(imageUrl);
    await saveFingerprintToDatabases(artifactId, code, fp);
    return fp;
  } catch (err: any) {
    console.warn(`[VisualDedup] Không thể tạo fingerprint cho ${code || artifactId}:`, err.message);
    return null;
  }
}

let isBackfillRunning = false;

export async function runFingerprintBackfill(maxItems = 100): Promise<{
  total: number;
  alreadyIndexed: number;
  newlyIndexed: number;
  failed: number;
}> {
  if (isBackfillRunning) {
    const catalog = await loadUnifiedCatalog();
    const indexed = catalog.filter((a) => Array.isArray(a.visualFingerprint?.clipEmbedding) && a.visualFingerprint!.clipEmbedding!.length > 0).length;
    return { total: catalog.length, alreadyIndexed: indexed, newlyIndexed: 0, failed: 0 };
  }

  isBackfillRunning = true;
  try {
    const catalog = await loadUnifiedCatalog();
    let alreadyIndexed = 0;
    let newlyIndexed = 0;
    let failed = 0;

    for (const art of catalog) {
      const hasClip = Array.isArray(art.visualFingerprint?.clipEmbedding) && art.visualFingerprint!.clipEmbedding!.length > 0;
      const primaryUrl = pickPrimaryImageUrl(art);
      if (hasClip && art.visualFingerprint?.sourceImageUrl === primaryUrl) {
        alreadyIndexed++;
        continue;
      }
      if (hasClip && !primaryUrl) {
        alreadyIndexed++;
        continue;
      }
      if (newlyIndexed + failed >= maxItems) continue;
      if (!primaryUrl) {
        failed++;
        continue;
      }
      const fp = await indexArtifactVisualFingerprint(art.id, art.code, primaryUrl);
      if (fp) newlyIndexed++;
      else failed++;
    }

    if (newlyIndexed > 0) {
      await cacheDelPattern('artifacts:*').catch(() => {});
    }

    return {
      total: catalog.length,
      alreadyIndexed,
      newlyIndexed,
      failed
    };
  } finally {
    isBackfillRunning = false;
  }
}

export function scheduleStartupFingerprintBackfill(): void {
  setTimeout(async () => {
    try {
      console.log('[VisualDedup] Bắt đầu kiểm tra & đồng bộ vector CLIP 512D cho các hiện vật chưa có dấu vân tay...');
      const res = await runFingerprintBackfill(200);
      console.log(`[VisualDedup] Hoàn tất đồng bộ ngầm: Tổng ${res.total}, Đã có sẵn ${res.alreadyIndexed}, Mới lập chỉ mục ${res.newlyIndexed}, Lỗi ${res.failed}`);
    } catch (err: any) {
      console.warn('[VisualDedup] Lỗi đồng bộ nền:', err.message);
    }
  }, 12000);
}

// ============================================================================
// HÀM CHÍNH KIỂM TRA TRÙNG LẶP HÌNH ẢNH HIỆN VẬT
// ============================================================================
export async function detectDuplicateArtifact(
  imageUrl: string,
  options?: { excludeArtifactId?: string; syncMissingLimit?: number }
): Promise<DuplicateCheckResult> {
  const t0 = Date.now();
  const probeFp = await extractVisualFingerprint(imageUrl);
  const catalog = await loadUnifiedCatalog();

  const excludeNorm = (options?.excludeArtifactId || '').trim().toLowerCase();
  const syncLimit = options?.syncMissingLimit ?? 8;

  // Tự động lập chỉ mục tại chỗ nếu còn ít hiện vật mới chưa có fingerprint
  let syncedNow = 0;
  for (const art of catalog) {
    if (excludeNorm && (art.id.toLowerCase() === excludeNorm || art.code.toLowerCase() === excludeNorm)) {
      continue;
    }
    const hasClip = Array.isArray(art.visualFingerprint?.clipEmbedding) && art.visualFingerprint!.clipEmbedding!.length > 0;
    if (!hasClip && syncedNow < syncLimit) {
      const artImg = pickPrimaryImageUrl(art);
      if (artImg) {
        const fp = await indexArtifactVisualFingerprint(art.id, art.code, artImg);
        if (fp) {
          art.visualFingerprint = fp;
          syncedNow++;
        }
      }
    }
  }

  // Nếu vẫn còn hiện vật chưa index do vượt syncLimit, đẩy tiến trình nền chạy tiếp không chặn request
  const remainingUnindexed = catalog.filter(
    (a) => !(Array.isArray(a.visualFingerprint?.clipEmbedding) && a.visualFingerprint!.clipEmbedding!.length > 0) && pickPrimaryImageUrl(a)
  ).length;
  if (remainingUnindexed > 0 && !isBackfillRunning) {
    runFingerprintBackfill(200).catch(() => {});
  }

  const matches: DuplicateMatchItem[] = [];
  let indexedCount = 0;

  for (const art of catalog) {
    if (excludeNorm && (art.id.toLowerCase() === excludeNorm || art.code.toLowerCase() === excludeNorm)) {
      continue;
    }
    const targetFp = art.visualFingerprint as ArtifactVisualFingerprint | undefined;
    if (!targetFp || !Array.isArray(targetFp.clipEmbedding) || targetFp.clipEmbedding.length === 0) {
      continue;
    }
    indexedCount++;

    const evalRes = evaluateFingerprintMatch(probeFp, targetFp);
    if (evalRes && evalRes.matched) {
      matches.push({
        artifactId: art.id,
        code: art.code,
        name: art.name,
        period: art.period,
        category: art.category,
        roomCode: art.roomCode,
        thumbnailUrl: art.thumbnailUrl || pickPrimaryImageUrl(art),
        model3dUrl: art.model3dUrl,
        matchLevel: evalRes.matchLevel,
        similarityPct: evalRes.similarityPct,
        metrics: evalRes.metrics,
        reasons: evalRes.reasons
      });
    }
  }

  matches.sort((a, b) => b.similarityPct - a.similarityPct);
  const topMatches = matches.slice(0, 3);
  const hasDuplicate = topMatches.some((m) => m.matchLevel === 'exact' || m.matchLevel === 'high');
  const hasSimilar = topMatches.length > 0;

  return {
    checked: true,
    hasDuplicate,
    hasSimilar,
    totalCatalogCount: catalog.length,
    indexedCatalogCount: indexedCount,
    timingMs: Date.now() - t0,
    fingerprintSummary: {
      sha256Short: probeFp.sha256.slice(0, 12),
      dhash: probeFp.dhash,
      phash: probeFp.phash,
      embeddingDim: probeFp.embeddingDim,
      isolatedForeground: Boolean(probeFp.isolatedForeground)
    },
    matches: topMatches,
    probeFingerprint: probeFp
  };
}
