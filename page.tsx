"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";

/**
 * COMPLETE Analyzer Page with:
 * - Real-time green stick figure (face + body)
 * - Ghost overlay (always or 3 checkpoints)
 * - Auto checkpoints + manual override
 * - Scoring + written evaluation
 *
 * Dependency:
 *   npm.cmd i @mediapipe/tasks-vision
 */

console.log("✅ RUNNING STABLE STICK + SCORE PAGE.TSX");

type Mode = "pitching" | "hitting";
type View = "side" | "front";
type GhostMode = "off" | "always" | "checkpoints";

type PitchCP = "foot_plant" | "max_sep" | "release";
type HitCP = "load" | "max_sep" | "contact";
type CP = PitchCP | HitCP;

type Clip = { id: string; name: string; url: string; createdAt: number };
type Pt = { x: number; y: number; z?: number; visibility?: number };

type FrameRec = { t: number; frame: number; lmks: Pt[]; sepDeg?: number };

type ScoreReport = {
  mode: Mode;
  overall: number;
  subs: { posture: number; stability: number; sequencing: number; efficiency: number; power: number };
  notes: string[];
  topFixes: string[];
};

const LM = {
  nose: 0,

  // Face points in MP Pose: 0..10 exist in many videos, not all.
  // 1..6 eyes, 7..8 ears, 9..10 mouth

  lShoulder: 11,
  rShoulder: 12,
  lElbow: 13,
  rElbow: 14,
  lWrist: 15,
  rWrist: 16,

  lHip: 23,
  rHip: 24,
  lKnee: 25,
  rKnee: 26,
  lAnkle: 27,
  rAnkle: 28,
} as const;

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);
const avg = (nums: number[]) => {
  const v = nums.filter((n) => Number.isFinite(n));
  if (!v.length) return NaN;
  return v.reduce((a, b) => a + b, 0) / v.length;
};

function mid(a: Pt, b: Pt): Pt {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

function angleFromVecDeg(vx: number, vy: number) {
  return (Math.atan2(vy, vx) * 180) / Math.PI;
}

function absAngleDiffDeg(a: number, b: number) {
  let d = Math.abs(a - b);
  while (d > 360) d -= 360;
  if (d > 180) d = 360 - d;
  return d;
}

function hipShoulderSeparationDeg(lmks: Pt[]) {
  const LSh = lmks[LM.lShoulder];
  const RSh = lmks[LM.rShoulder];
  const LHp = lmks[LM.lHip];
  const RHp = lmks[LM.rHip];
  if (!LSh || !RSh || !LHp || !RHp) return NaN;

  const shAng = angleFromVecDeg(RSh.x - LSh.x, RSh.y - LSh.y);
  const hipAng = angleFromVecDeg(RHp.x - LHp.x, RHp.y - LHp.y);
  return absAngleDiffDeg(shAng, hipAng);
}

function trunkTiltDeg(lmks: Pt[]) {
  const LSh = lmks[LM.lShoulder];
  const RSh = lmks[LM.rShoulder];
  const LHp = lmks[LM.lHip];
  const RHp = lmks[LM.rHip];
  if (!LSh || !RSh || !LHp || !RHp) return NaN;

  const shMid = mid(LSh, RSh);
  const hpMid = mid(LHp, RHp);
  const vx = shMid.x - hpMid.x;
  const vy = shMid.y - hpMid.y;

  // tilt from vertical (0 = vertical)
  return Math.abs(angleFromVecDeg(vx, -vy));
}

function strideProxy(lmks: Pt[]) {
  const LA = lmks[LM.lAnkle];
  const RA = lmks[LM.rAnkle];
  if (!LA || !RA) return NaN;
  return Math.abs(RA.x - LA.x);
}

/** -------- Drawing -------- */
function drawDot(ctx: CanvasRenderingContext2D, p: Pt, W: number, H: number, r = 3) {
  ctx.beginPath();
  ctx.arc(p.x * W, p.y * H, r, 0, Math.PI * 2);
  ctx.fill();
}

function drawLine(ctx: CanvasRenderingContext2D, a: Pt, b: Pt, W: number, H: number, w = 2) {
  ctx.lineWidth = w;
  ctx.beginPath();
  ctx.moveTo(a.x * W, a.y * H);
  ctx.lineTo(b.x * W, b.y * H);
  ctx.stroke();
}

function drawSkeleton(ctx: CanvasRenderingContext2D, lmks: Pt[], W: number, H: number) {
  const P = (i: number) => lmks[i];

  // Body bones
  const bones: [number, number][] = [
    [LM.lShoulder, LM.rShoulder],
    [LM.lShoulder, LM.lElbow],
    [LM.lElbow, LM.lWrist],
    [LM.rShoulder, LM.rElbow],
    [LM.rElbow, LM.rWrist],

    [LM.lShoulder, LM.lHip],
    [LM.rShoulder, LM.rHip],
    [LM.lHip, LM.rHip],

    [LM.lHip, LM.lKnee],
    [LM.lKnee, LM.lAnkle],
    [LM.rHip, LM.rKnee],
    [LM.rKnee, LM.rAnkle],
  ];

  for (const [a, b] of bones) {
    const pa = P(a);
    const pb = P(b);
    if (!pa || !pb) continue;
    drawLine(ctx, pa, pb, W, H, 2);
  }

  // Face landmarks (0..10)
  const faceLines: [number, number][] = [
    [1, 2],
    [2, 3],
    [4, 5],
    [5, 6],
    [7, 0],
    [0, 8],
    [9, 10],
    [3, 7],
    [6, 8],
  ];

  for (const [a, b] of faceLines) {
    const pa = P(a);
    const pb = P(b);
    if (!pa || !pb) continue;
    drawLine(ctx, pa, pb, W, H, 1.5);
  }

  const joints = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    LM.lShoulder, LM.rShoulder,
    LM.lElbow, LM.rElbow,
    LM.lWrist, LM.rWrist,
    LM.lHip, LM.rHip,
    LM.lKnee, LM.rKnee,
    LM.lAnkle, LM.rAnkle,
  ];

  for (const j of joints) {
    const pj = P(j);
    if (!pj) continue;
    drawDot(ctx, pj, W, H, j <= 10 ? 2 : 3);
  }
}

/** -------- Checkpoint detection (simple but stable) -------- */
function chooseDominantWrist(hist: FrameRec[]) {
  let sumL = 0, sumR = 0;
  for (let i = 1; i < hist.length; i++) {
    const p = hist[i - 1].lmks;
    const c = hist[i].lmks;
    const pLW = p[LM.lWrist], cLW = c[LM.lWrist];
    const pRW = p[LM.rWrist], cRW = c[LM.rWrist];
    if (pLW && cLW) sumL += dist(pLW, cLW);
    if (pRW && cRW) sumR += dist(pRW, cRW);
  }
  return sumR >= sumL ? "R" : "L";
}

function detectFootPlant(hist: FrameRec[], fps: number) {
  if (hist.length < 20) return null;

  let xTravelL = 0, xTravelR = 0;
  for (let i = 1; i < hist.length; i++) {
    const p = hist[i - 1].lmks;
    const c = hist[i].lmks;
    const pLA = p[LM.lAnkle], cLA = c[LM.lAnkle];
    const pRA = p[LM.rAnkle], cRA = c[LM.rAnkle];
    if (pLA && cLA) xTravelL += Math.abs(cLA.x - pLA.x);
    if (pRA && cRA) xTravelR += Math.abs(cRA.x - pRA.x);
  }
  const leadIdx = xTravelR >= xTravelL ? LM.rAnkle : LM.lAnkle;

  const stableWindow = Math.max(6, Math.round(fps * 0.06));
  const stableThr = 0.0025;

  for (let i = 0; i < hist.length - stableWindow; i++) {
    const base = hist[i].lmks[leadIdx];
    if (!base) continue;
    let ok = true;
    for (let j = 1; j <= stableWindow; j++) {
      const cur = hist[i + j].lmks[leadIdx];
      if (!cur || Math.abs(cur.y - base.y) > stableThr) { ok = false; break; }
    }
    if (ok) return hist[i].frame;
  }
  return null;
}

function detectRelease(hist: FrameRec[]) {
  if (hist.length < 20) return null;
  const side = chooseDominantWrist(hist);
  const wIdx = side === "R" ? LM.rWrist : LM.lWrist;

  let best = -Infinity;
  let bestFrame: number | null = null;
  for (let i = 1; i < hist.length; i++) {
    const a = hist[i - 1].lmks[wIdx];
    const b = hist[i].lmks[wIdx];
    if (!a || !b) continue;
    const v = dist(a, b);
    if (v > best) { best = v; bestFrame = hist[i].frame; }
  }
  return bestFrame;
}

function detectContact(hist: FrameRec[]) {
  if (hist.length < 20) return null;
  const side = chooseDominantWrist(hist);
  const wIdx = side === "R" ? LM.rWrist : LM.lWrist;

  const start = Math.floor(hist.length * 0.6);
  let best = -Infinity;
  let bestFrame: number | null = null;
  for (let i = Math.max(2, start); i < hist.length; i++) {
    const a = hist[i - 1].lmks[wIdx];
    const b = hist[i].lmks[wIdx];
    if (!a || !b) continue;
    const v = dist(a, b);
    if (v > best) { best = v; bestFrame = hist[i].frame; }
  }
  return bestFrame;
}

function detectLoad(hist: FrameRec[]) {
  if (hist.length < 20) return null;
  const side = chooseDominantWrist(hist);
  const wIdx = side === "R" ? LM.rWrist : LM.lWrist;

  const window = hist.slice(0, Math.floor(hist.length * 0.55));
  if (window.length < 10) return null;

  const start = window[0].lmks[wIdx];
  const end = window[window.length - 1].lmks[wIdx];
  if (!start || !end) return window[Math.floor(window.length * 0.25)].frame;

  const dir = Math.sign(end.x - start.x) || 1;

  for (let i = 1; i < window.length; i++) {
    const p = window[i - 1].lmks[wIdx];
    const c = window[i].lmks[wIdx];
    if (!p || !c) continue;
    const dx = c.x - p.x;
    if (Math.sign(dx) === -dir && Math.abs(dx) > 0.001) return window[i - 1].frame;
  }
  return window[Math.floor(window.length * 0.25)].frame;
}

function detectMaxSeparation(hist: FrameRec[], startFrame?: number, endFrame?: number) {
  let best = -Infinity;
  let bestFrame: number | null = null;

  const lo = typeof startFrame === "number" ? startFrame : -Infinity;
  const hi = typeof endFrame === "number" ? endFrame : Infinity;

  for (const fr of hist) {
    if (fr.frame < lo || fr.frame > hi) continue;
    const sep = fr.sepDeg ?? hipShoulderSeparationDeg(fr.lmks);
    if (!Number.isFinite(sep)) continue;
    if (sep > best) { best = sep; bestFrame = fr.frame; }
  }
  return bestFrame;
}

function cpLabel(mode: Mode, cp: CP) {
  if (mode === "pitching") {
    if (cp === "foot_plant") return "Foot Plant";
    if (cp === "max_sep") return "Max Separation";
    return "Release";
  } else {
    if (cp === "load") return "Load";
    if (cp === "max_sep") return "Max Separation";
    return "Contact";
  }
}

function fmtNum(v: number, d = 1) {
  if (!Number.isFinite(v)) return "—";
  return v.toFixed(d);
}

/** -------- Scoring -------- */
function scoreClamp(x: number) { return clamp(x, 0, 100); }

function scoreFromRange(value: number, goodLo: number, goodHi: number, badLo: number, badHi: number) {
  if (!Number.isFinite(value)) return 0;
  if (value >= goodLo && value <= goodHi) return 100;

  if (value < goodLo) {
    const t = (value - badLo) / (goodLo - badLo);
    return scoreClamp(100 * t);
  } else {
    const t = (badHi - value) / (badHi - goodHi);
    return scoreClamp(100 * t);
  }
}

/** -------- UI bits -------- */
function MetricCard({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <div style={{ background: "#0c121b", border: "1px solid #1b2332", borderRadius: 12, padding: 10 }}>
      <div style={{ fontSize: 11, color: "#9db0c8", fontWeight: 900 }}>{label}</div>
      <div style={{ fontSize: 18, fontWeight: 900, marginTop: 4 }}>{value}</div>
      <div style={{ fontSize: 11, color: "#9db0c8", marginTop: 2 }}>{hint}</div>
    </div>
  );
}

export default function Page() {
  const [mode, setMode] = useState<Mode>("pitching");
  const [view, setView] = useState<View>("side");
  const [fps, setFps] = useState(120);

  const [clips, setClips] = useState<Clip[]>([]);
  const [mainId, setMainId] = useState<string | null>(null);
  const [ghostId, setGhostId] = useState<string | null>(null);

  const mainClip = useMemo(() => clips.find((c) => c.id === mainId) || null, [clips, mainId]);
  const ghostClip = useMemo(() => clips.find((c) => c.id === ghostId) || null, [clips, ghostId]);

  const [ghostMode, setGhostMode] = useState<GhostMode>("checkpoints");
  const [ghostOpacity, setGhostOpacity] = useState(0.35);

  const [poseReady, setPoseReady] = useState(false);
  const [poseErr, setPoseErr] = useState<string | null>(null);
  const poseRef = useRef<any>(null);

  const vidRef = useRef<HTMLVideoElement | null>(null);
  const ghostVidRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const rafRef = useRef<number | null>(null);

  // realtime landmarks (NO state lag)
  const mainLmksRef = useRef<Pt[] | null>(null);
  const ghostLmksRef = useRef<Pt[] | null>(null);

  // histories
  const histRef = useRef<FrameRec[]>([]);
  const ghostHistRef = useRef<FrameRec[]>([]);

  // baselines
  const baseNoseRef = useRef<Pt | null>(null);
  const baseWristRef = useRef<Pt | null>(null);
  const ghostBaseNoseRef = useRef<Pt | null>(null);
  const ghostBaseWristRef = useRef<Pt | null>(null);

  // checkpoints
  const [cpMain, setCpMain] = useState<Partial<Record<CP, number>>>({});
  const [cpGhost, setCpGhost] = useState<Partial<Record<CP, number>>>({});

  // live metrics
  const [live, setLive] = useState({
    sep: NaN, tilt: NaN, stride: NaN, headDrift: NaN, handPath: NaN, relHeight: NaN,
  });

  // stick
  const [showSkeleton, setShowSkeleton] = useState(true);

  // scoring modal
  const [scoreOpen, setScoreOpen] = useState(false);
  const [scoreReport, setScoreReport] = useState<ScoreReport | null>(null);

  const cpList: CP[] = useMemo(() => {
    return mode === "pitching"
      ? (["foot_plant", "max_sep", "release"] as PitchCP[])
      : (["load", "max_sep", "contact"] as HitCP[]);
  }, [mode]);

  /** -------- Load MediaPipe Pose (correct) -------- */
  useEffect(() => {
    let cancelled = false;

    (async () => {
      try {
        const vision: any = await import("@mediapipe/tasks-vision");
        const FilesetResolver = vision?.FilesetResolver;
        const PoseLandmarker = vision?.PoseLandmarker;
        const VisionRunningMode = vision?.VisionRunningMode;

        const resolver = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );

        const pose = await PoseLandmarker.createFromOptions(resolver, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
          },
          runningMode: VisionRunningMode?.VIDEO ?? "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.6,
          minPosePresenceConfidence: 0.6,
          minTrackingConfidence: 0.6,
        });

        if (!cancelled) {
          poseRef.current = pose;
          setPoseReady(true);
          setPoseErr(null);
        }
      } catch (e: any) {
        if (cancelled) return;
        setPoseErr(e?.message || String(e));
        setPoseReady(false);
      }
    })();

    return () => { cancelled = true; };
  }, []);

  /** Reset analysis when key switches change */
  useEffect(() => {
    histRef.current = [];
    ghostHistRef.current = [];

    baseNoseRef.current = null;
    baseWristRef.current = null;
    ghostBaseNoseRef.current = null;
    ghostBaseWristRef.current = null;

    mainLmksRef.current = null;
    ghostLmksRef.current = null;

    setCpMain({});
    setCpGhost({});
    setScoreOpen(false);
    setScoreReport(null);

    setLive({ sep: NaN, tilt: NaN, stride: NaN, headDrift: NaN, handPath: NaN, relHeight: NaN });
  }, [mode, view, mainId, ghostId, fps]);

  function addClips(files: FileList | null) {
    if (!files || files.length === 0) return;
    const added: Clip[] = [];
    for (const f of Array.from(files)) {
      const url = URL.createObjectURL(f);
      added.push({ id: crypto.randomUUID(), name: f.name, url, createdAt: Date.now() });
    }
    setClips((prev) => {
      const next = [...added, ...prev].sort((a, b) => b.createdAt - a.createdAt);
      if (!mainId && next.length) setMainId(next[0].id);
      return next;
    });
  }

  function stopLoop() {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
  }

  function startLoop() {
    if (rafRef.current != null) return;
    rafRef.current = requestAnimationFrame(tick);
  }

  function isCPComplete(modeX: Mode, cps: Partial<Record<CP, number>>) {
    return modeX === "pitching"
      ? typeof cps["foot_plant"] === "number" && typeof cps["max_sep"] === "number" && typeof cps["release"] === "number"
      : typeof cps["load"] === "number" && typeof cps["max_sep"] === "number" && typeof cps["contact"] === "number";
  }

  function autoCheckpoints(modeX: Mode, hist: FrameRec[], fpsX: number, current: Partial<Record<CP, number>>) {
    if (hist.length < 20) return null;

    if (modeX === "pitching") {
      const fp = typeof current["foot_plant"] === "number" ? current["foot_plant"] : detectFootPlant(hist, fpsX);
      const rel = typeof current["release"] === "number" ? current["release"] : detectRelease(hist);
      const maxSep =
        typeof current["max_sep"] === "number"
          ? current["max_sep"]
          : detectMaxSeparation(hist, fp ?? undefined, rel ?? undefined);

      const out: Partial<Record<CP, number>> = {};
      if (fp != null) out["foot_plant"] = fp;
      if (maxSep != null) out["max_sep"] = maxSep;
      if (rel != null) out["release"] = rel;
      return out;
    } else {
      const load = typeof current["load"] === "number" ? current["load"] : detectLoad(hist);
      const contact = typeof current["contact"] === "number" ? current["contact"] : detectContact(hist);
      const maxSep =
        typeof current["max_sep"] === "number"
          ? current["max_sep"]
          : detectMaxSeparation(hist, load ?? undefined, contact ?? undefined);

      const out: Partial<Record<CP, number>> = {};
      if (load != null) out["load"] = load;
      if (maxSep != null) out["max_sep"] = maxSep;
      if (contact != null) out["contact"] = contact;
      return out;
    }
  }

  function currentFrameMain() {
    const v = vidRef.current;
    if (!v) return null;
    return Math.round(v.currentTime * fps);
  }

  function currentFrameGhost() {
    const gv = ghostVidRef.current;
    if (!gv) return null;
    return Math.round(gv.currentTime * fps);
  }

  function setMainCP(cp: CP) {
    const f = currentFrameMain();
    if (typeof f !== "number") return;
    setCpMain((prev) => ({ ...prev, [cp]: f }));
  }

  function setGhostCP(cp: CP) {
    const f = currentFrameGhost();
    if (typeof f !== "number") return;
    setCpGhost((prev) => ({ ...prev, [cp]: f }));
  }

  function findNearestCP(frameNow: number, cps: Partial<Record<CP, number>>, windowFrames: number) {
    for (const cp of cpList) {
      const f = cps[cp];
      if (typeof f === "number" && Math.abs(frameNow - f) <= windowFrames) return cp;
    }
    return null;
  }

  /** ✅ FIXED: detectForVideo returns result synchronously */
  function detectPoseOnVideo(video: HTMLVideoElement): Pt[] {
    const pose = poseRef.current;
    if (!pose) return [];
    const res = pose.detectForVideo(video, performance.now());
    const lmks: Pt[] = res?.landmarks?.[0] || [];
    return lmks;
  }

  function tick() {
    const v = vidRef.current;
    const c = canvasRef.current;

    if (!v || !c || !poseRef.current) {
      rafRef.current = requestAnimationFrame(tick);
      return;
    }
    if (v.readyState < 2) {
      rafRef.current = requestAnimationFrame(tick);
      return;
    }

    const ctx = c.getContext("2d");
    if (!ctx) return;

    const W = (c.width = v.videoWidth || 1280);
    const H = (c.height = v.videoHeight || 720);

    // draw main frame
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(v, 0, 0, W, H);

    // ghost overlay (video)
    if (ghostMode !== "off" && ghostClip) {
      const gv = ghostVidRef.current;
      if (gv && gv.readyState >= 2) {
        if (ghostMode === "always") {
          gv.currentTime = v.currentTime;
        } else if (ghostMode === "checkpoints") {
          const frameNow = Math.round(v.currentTime * fps);
          const near = findNearestCP(frameNow, cpMain, 2);
          if (near) {
            const gFrame = cpGhost[near];
            if (typeof gFrame === "number") gv.currentTime = gFrame / fps;
          } else {
            gv.currentTime = v.currentTime;
          }
        }

        ctx.save();
        ctx.globalAlpha = ghostOpacity;
        ctx.drawImage(gv, 0, 0, W, H);
        ctx.restore();
      }
    }

    // ✅ Pose detect main (synchronous)
    const lmks = detectPoseOnVideo(v);
    if (lmks.length) {
      mainLmksRef.current = lmks;

      const t = v.currentTime;
      const frame = Math.round(t * fps);
      const sep = hipShoulderSeparationDeg(lmks);

      histRef.current.push({ t, frame, lmks, sepDeg: sep });
      const maxLen = Math.max(400, Math.round(fps * 8));
      if (histRef.current.length > maxLen) histRef.current.shift();

      if (!baseNoseRef.current && lmks[LM.nose]) baseNoseRef.current = lmks[LM.nose];
      if (!baseWristRef.current) baseWristRef.current = lmks[LM.rWrist] || lmks[LM.lWrist] || null;

      const tilt = trunkTiltDeg(lmks);
      const stride = strideProxy(lmks);

      const nose = lmks[LM.nose];
      const wr = lmks[LM.rWrist] || lmks[LM.lWrist];
      const headDrift = nose && baseNoseRef.current ? dist(nose, baseNoseRef.current) : NaN;
      const handPath = wr && baseWristRef.current ? dist(wr, baseWristRef.current) : NaN;
      const relHeight = wr ? 1 - wr.y : NaN;

      setLive({ sep, tilt, stride, headDrift, handPath, relHeight });

      const next = autoCheckpoints(mode, histRef.current, fps, cpMain);
      if (next) setCpMain((prev) => ({ ...prev, ...next }));
    }

    // ✅ Pose detect ghost (if enabled)
    if (ghostMode !== "off" && ghostClip) {
      const gv = ghostVidRef.current;
      if (gv && gv.readyState >= 2) {
        const gLmks = detectPoseOnVideo(gv);
        if (gLmks.length) {
          ghostLmksRef.current = gLmks;
          if (!ghostBaseNoseRef.current && gLmks[LM.nose]) ghostBaseNoseRef.current = gLmks[LM.nose];
          if (!ghostBaseWristRef.current) ghostBaseWristRef.current = gLmks[LM.rWrist] || gLmks[LM.lWrist] || null;
        }
      }
    }

    // draw stick figures
    if (showSkeleton && mainLmksRef.current?.length) {
      ctx.save();
      ctx.strokeStyle = "rgba(0,255,160,0.95)";
      ctx.fillStyle = "rgba(0,255,160,0.95)";
      drawSkeleton(ctx, mainLmksRef.current, W, H);
      ctx.restore();
    }

    if (showSkeleton && ghostMode !== "off" && ghostLmksRef.current?.length) {
      ctx.save();
      ctx.strokeStyle = `rgba(255,255,255,${ghostOpacity})`;
      ctx.fillStyle = `rgba(255,255,255,${ghostOpacity})`;
      drawSkeleton(ctx, ghostLmksRef.current, W, H);
      ctx.restore();
    }

    if (!v.paused && !v.ended) rafRef.current = requestAnimationFrame(tick);
    else rafRef.current = null;
  }

  /** Build ghost checkpoints by sampling early portion (fast) */
  async function buildGhostCheckpoints() {
    if (!ghostClip || !poseReady) return;
    const gv = ghostVidRef.current;
    if (!gv) return;

    if (!Number.isFinite(gv.duration) || gv.duration === 0) {
      await new Promise<void>((resolve) => {
        const on = () => { gv.removeEventListener("loadedmetadata", on); resolve(); };
        gv.addEventListener("loadedmetadata", on);
      });
    }

    gv.pause();
    ghostHistRef.current = [];
    setCpGhost({});
    ghostLmksRef.current = null;
    ghostBaseNoseRef.current = null;
    ghostBaseWristRef.current = null;

    const analyzeWindow = mode === "pitching" ? Math.min(gv.duration || 0, 4.0) : Math.min(gv.duration || 0, 3.0);
    const samples = mode === "pitching" ? 120 : 90;

    for (let i = 0; i < samples; i++) {
      const t = (i / (samples - 1)) * analyzeWindow;
      gv.currentTime = t;

      await new Promise<void>((resolve) => {
        const on = () => { gv.removeEventListener("seeked", on); setTimeout(resolve, 8); };
        gv.addEventListener("seeked", on);
      });

      if (gv.readyState < 2) continue;

      const lmks = detectPoseOnVideo(gv);
      if (!lmks.length) continue;

      ghostLmksRef.current = lmks;

      if (!ghostBaseNoseRef.current && lmks[LM.nose]) ghostBaseNoseRef.current = lmks[LM.nose];
      if (!ghostBaseWristRef.current) ghostBaseWristRef.current = lmks[LM.rWrist] || lmks[LM.lWrist] || null;

      const frame = Math.round(t * fps);
      const sep = hipShoulderSeparationDeg(lmks);
      ghostHistRef.current.push({ t, frame, lmks, sepDeg: sep });
    }

    ghostHistRef.current.sort((a, b) => a.t - b.t);
    const found = autoCheckpoints(mode, ghostHistRef.current, fps, {});
    if (found) setCpGhost(found);
  }

  useEffect(() => {
    if (!ghostClip || !poseReady) return;
    const t = setTimeout(() => buildGhostCheckpoints(), 200);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ghostId, mode, fps, poseReady]);

  function computeScore(): ScoreReport | null {
    // scoring requires CPs exist on main
    if (!isCPComplete(mode, cpMain)) return null;

    // pull frames at CPs
    const rows: { sep: number; tilt: number; drift: number; path: number; stride: number }[] = [];
    const baseN = baseNoseRef.current;
    const baseW = baseWristRef.current;

    for (const cp of cpList) {
      const f = cpMain[cp];
      if (typeof f !== "number") continue;

      // nearest in history
      const hist = histRef.current;
      if (!hist.length) continue;

      let best = hist[0];
      let bestD = Math.abs(hist[0].frame - f);
      for (let i = 1; i < hist.length; i++) {
        const d = Math.abs(hist[i].frame - f);
        if (d < bestD) { bestD = d; best = hist[i]; }
      }

      const lmks = best.lmks;
      const sep = hipShoulderSeparationDeg(lmks);
      const tilt = trunkTiltDeg(lmks);
      const stride = strideProxy(lmks);

      const nose = lmks[LM.nose];
      const wr = lmks[LM.rWrist] || lmks[LM.lWrist];
      const drift = nose && baseN ? dist(nose, baseN) : NaN;
      const path = wr && baseW ? dist(wr, baseW) : NaN;

      rows.push({ sep, tilt, drift, path, stride });
    }

    if (!rows.length) return null;

    const sepAvg = avg(rows.map((r) => r.sep));
    const tiltAvg = avg(rows.map((r) => r.tilt));
    const driftAvg = avg(rows.map((r) => r.drift));
    const pathAvg = avg(rows.map((r) => r.path));
    const strideAvg = avg(rows.map((r) => r.stride));

    const isPitch = mode === "pitching";

    const posture = scoreFromRange(tiltAvg, 0, isPitch ? 18 : 22, 0, 45);
    const stability = scoreFromRange(driftAvg, 0, 0.02, 0.08, 0.12);
    const efficiency = scoreFromRange(pathAvg, isPitch ? 0.02 : 0.03, isPitch ? 0.10 : 0.14, 0.22, 0.30);

    const sepPeak = Math.max(...rows.map((r) => (Number.isFinite(r.sep) ? r.sep : -Infinity)));
    const sequencing = scoreFromRange(sepPeak, isPitch ? 25 : 30, isPitch ? 70 : 85, 5, 110);

    const strideScore = scoreFromRange(strideAvg, 0.18, 0.40, 0.05, 0.60);
    const power = scoreClamp(0.55 * sequencing + 0.45 * strideScore);

    const weights = isPitch
      ? { posture: 0.20, stability: 0.25, sequencing: 0.25, efficiency: 0.15, power: 0.15 }
      : { posture: 0.15, stability: 0.20, sequencing: 0.30, efficiency: 0.20, power: 0.15 };

    const overall = scoreClamp(
      posture * weights.posture +
        stability * weights.stability +
        sequencing * weights.sequencing +
        efficiency * weights.efficiency +
        power * weights.power
    );

    const notes: string[] = [];
    const fixes: string[] = [];

    if (sequencing < 60) {
      notes.push(isPitch ? "Hips + torso are likely rotating together (early torso)." : "You’re losing stretch—hips/shoulders fire too close.");
      fixes.push(isPitch ? "Keep chest closed longer into foot plant." : "Hold shoulders as hips start.");
    } else {
      notes.push("Separation pattern is strong at the key moment.");
    }

    if (stability < 70) {
      notes.push("Head drift is elevated. Timing/control suffer.");
      fixes.push("Quiet the head through the main event window.");
    }

    if (posture < 70) {
      notes.push("Trunk tilt is high. Often a bracing/timing compensation.");
      fixes.push("Brace the front side; stabilize hips to reduce tilt.");
    }

    if (efficiency < 70) {
      notes.push("Hand path is long/inefficient (wrap/drift).");
      fixes.push(isPitch ? "Tighten hand break and path into launch." : "Shorten knob path; avoid wrap.");
    }

    const topFixes = Array.from(new Set(fixes)).slice(0, 3);

    return {
      mode,
      overall: Math.round(overall),
      subs: {
        posture: Math.round(posture),
        stability: Math.round(stability),
        sequencing: Math.round(sequencing),
        efficiency: Math.round(efficiency),
        power: Math.round(power),
      },
      notes,
      topFixes: topFixes.length ? topFixes : ["Set checkpoints more accurately, then re-score."],
    };
  }

  function handleScoreClick() {
    const rep = computeScore();
    if (!rep) return;
    setScoreReport(rep);
    setScoreOpen(true);
  }

  const styles = useMemo(() => {
    return {
      page: {
        minHeight: "100vh",
        background: "#07090d",
        color: "#e9eef5",
        padding: 16,
        fontFamily:
          'system-ui, -apple-system, Segoe UI, Roboto, "Helvetica Neue", Arial, "Noto Sans", "Liberation Sans", sans-serif',
      } as React.CSSProperties,
      card: {
        background: "#0b0f16",
        border: "1px solid #1b2332",
        borderRadius: 14,
        padding: 12,
        boxShadow: "0 10px 30px rgba(0,0,0,0.35)",
      } as React.CSSProperties,
      h1: { margin: 0, fontSize: 16, fontWeight: 900 } as React.CSSProperties,
      sub: { marginTop: 4, fontSize: 12, color: "#9db0c8" } as React.CSSProperties,
      row: { display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" } as React.CSSProperties,
      btn: (active?: boolean) =>
        ({
          padding: "8px 10px",
          borderRadius: 10,
          border: "1px solid " + (active ? "#3b82f6" : "#2a354a"),
          background: active ? "rgba(59,130,246,0.15)" : "#0c121b",
          color: "#e9eef5",
          cursor: "pointer",
          fontSize: 12,
          fontWeight: 700,
        }) as React.CSSProperties,
      input: {
        background: "#0c121b",
        border: "1px solid #2a354a",
        borderRadius: 10,
        padding: "7px 10px",
        color: "#e9eef5",
        fontSize: 12,
      } as React.CSSProperties,
      pill: {
        fontSize: 11,
        padding: "4px 8px",
        border: "1px solid #2a354a",
        borderRadius: 999,
        color: "#b9c7da",
        background: "#0c121b",
        fontWeight: 700,
      } as React.CSSProperties,
      grid: { display: "grid", gridTemplateColumns: "1.45fr 1fr", gap: 12 } as React.CSSProperties,
      videoWrap: {
        position: "relative",
        aspectRatio: "16/9",
        background: "#000",
        borderRadius: 12,
        overflow: "hidden",
        border: "1px solid #1b2332",
      } as React.CSSProperties,
      video: { position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain" } as React.CSSProperties,
      canvas: { position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" } as React.CSSProperties,
      hint: { fontSize: 12, color: "#9db0c8" } as React.CSSProperties,
    };
  }, []);

  return (
    <div style={styles.page}>
      <div style={{ ...styles.card, marginBottom: 12 }}>
        <div style={{ display: "flex", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
          <div>
            <div style={styles.h1}>Swing & Pitch Analyzer — Stick Figure + Ghost + Score</div>
            <div style={styles.sub}>
              <span style={styles.pill}>View: {view}</span> <span style={styles.pill}>Mode: {mode}</span>
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <span style={styles.pill}>{poseReady ? "Pose: Ready" : poseErr ? "Pose: Error" : "Pose: Loading"}</span>
            {poseErr && <span style={{ ...styles.pill, borderColor: "#4a2a2a", color: "#ffd5d5" }}>{poseErr}</span>}
          </div>
        </div>

        <div style={{ height: 10 }} />

        <div style={styles.row}>
          <div style={styles.row}>
            <span style={styles.pill}>Mode</span>
            <button style={styles.btn(mode === "pitching")} onClick={() => setMode("pitching")}>Pitching</button>
            <button style={styles.btn(mode === "hitting")} onClick={() => setMode("hitting")}>Hitting</button>
          </div>

          <div style={styles.row}>
            <span style={styles.pill}>View</span>
            <button style={styles.btn(view === "side")} onClick={() => setView("side")}>Side</button>
            <button style={styles.btn(view === "front")} onClick={() => setView("front")}>Front</button>
          </div>

          <div style={styles.row}>
            <span style={styles.pill}>FPS</span>
            <input
              style={{ ...styles.input, width: 90 }}
              type="number"
              min={30}
              max={240}
              value={fps}
              onChange={(e) => setFps(clamp(Number(e.target.value) || 120, 30, 240))}
            />
          </div>

          <div style={styles.row}>
            <span style={styles.pill}>Ghost</span>
            <select style={styles.input} value={ghostMode} onChange={(e) => setGhostMode(e.target.value as GhostMode)}>
              <option value="off">Off</option>
              <option value="always">Always</option>
              <option value="checkpoints">3 checkpoints</option>
            </select>

            <span style={styles.pill}>Opacity</span>
            <input
              type="range"
              min={0.1}
              max={0.8}
              step={0.05}
              value={ghostOpacity}
              onChange={(e) => setGhostOpacity(Number(e.target.value))}
            />
            <span style={styles.pill}>{ghostOpacity.toFixed(2)}</span>

            <button style={styles.btn()} onClick={buildGhostCheckpoints} disabled={!ghostClip || !poseReady}>
              Rebuild Ghost CP
            </button>

            <button style={styles.btn(showSkeleton)} onClick={() => setShowSkeleton((s) => !s)}>
              Stick Figure
            </button>
          </div>

          <label style={{ ...styles.btn(), display: "inline-flex", alignItems: "center", gap: 8 }}>
            Add Clips
            <input type="file" accept="video/*" multiple style={{ display: "none" }} onChange={(e) => addClips(e.target.files)} />
          </label>
        </div>
      </div>

      <div style={styles.grid as any}>
        {/* LEFT */}
        <div style={styles.card}>
          <div style={{ display: "flex", justifyContent: "space-between", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <span style={styles.pill}>Main</span>
              <span style={styles.pill}>{mainClip ? mainClip.name : "None"}</span>
              <span style={styles.pill}>Ghost</span>
              <span style={styles.pill}>{ghostClip ? ghostClip.name : "None"}</span>
            </div>

            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button style={styles.btn()} onClick={() => vidRef.current?.play()} disabled={!mainClip}>Play</button>
              <button style={styles.btn()} onClick={() => vidRef.current?.pause()} disabled={!mainClip}>Pause</button>
              <button
                style={styles.btn()}
                onClick={() => { const v = vidRef.current; if (v) v.currentTime = 0; }}
                disabled={!mainClip}
              >
                Reset
              </button>

              <button style={styles.btn()} onClick={handleScoreClick} disabled={!isCPComplete(mode, cpMain)}>
                Score Session
              </button>
            </div>
          </div>

          <div style={{ height: 10 }} />

          <div style={styles.videoWrap}>
            {!mainClip ? (
              <div style={{ padding: 14, color: "#9db0c8", fontSize: 13 }}>
                Add clips, then select a Main clip below. Ghost clip optional.
              </div>
            ) : (
              <>
                <video
                  ref={vidRef}
                  src={mainClip.url}
                  controls
                  playsInline
                  style={styles.video}
                  onPlay={() => startLoop()}
                  onPause={() => stopLoop()}
                />
                {ghostClip && <video ref={ghostVidRef} src={ghostClip.url} muted playsInline preload="auto" style={{ display: "none" }} />}
                <canvas ref={canvasRef} style={styles.canvas} />

                <div style={{ position: "absolute", left: 10, top: 10, display: "grid", gap: 6 }}>
                  {cpList.map((cp) => (
                    <div key={cp} style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                      <span style={styles.pill}>
                        {cpLabel(mode, cp)}: {typeof cpMain[cp] === "number" ? `${cpMain[cp]}` : "—"}
                        {ghostClip ? ` | G: ${typeof cpGhost[cp] === "number" ? cpGhost[cp] : "—"}` : ""}
                      </span>
                      <button style={styles.btn()} onClick={() => setMainCP(cp)} disabled={!mainClip}>Set Main = Now</button>
                      <button style={styles.btn()} onClick={() => setGhostCP(cp)} disabled={!ghostClip}>Set Ghost = Now</button>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>

          <div style={{ height: 12 }} />

          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 10 }}>
            <MetricCard label="Separation" value={`${fmtNum(live.sep, 1)}°`} hint="Hip–shoulder angle diff" />
            <MetricCard label="Trunk Tilt" value={`${fmtNum(live.tilt, 1)}°`} hint="Tilt from vertical" />
            <MetricCard label="Stride" value={`${fmtNum(live.stride * 100, 1)}%w`} hint="Ankle span proxy" />
            <MetricCard label="Head Drift" value={`${fmtNum(live.headDrift * 100, 2)}%w`} hint="Nose travel from baseline" />
            <MetricCard label="Hand Path" value={`${fmtNum(live.handPath * 100, 2)}%w`} hint="Wrist travel from baseline" />
            <MetricCard label="Release Height" value={`${fmtNum(live.relHeight * 100, 1)}%h`} hint="1 - wrist.y proxy" />
          </div>

          <div style={{ height: 12 }} />
          <div style={styles.hint}>
            If Score is disabled: play 1–3 seconds so CPs auto-fill, or scrub and click “Set Main = Now” on each checkpoint.
          </div>
        </div>

        {/* RIGHT */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={styles.card}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <div style={{ fontWeight: 900, fontSize: 13 }}>Clip Library</div>
              <div style={{ display: "flex", gap: 8 }}>
                <button style={styles.btn()} onClick={() => { setMainId(null); setGhostId(null); }} disabled={!clips.length}>
                  Unselect
                </button>
                <button
                  style={styles.btn()}
                  onClick={() => {
                    clips.forEach((c) => URL.revokeObjectURL(c.url));
                    setClips([]);
                    setMainId(null);
                    setGhostId(null);
                  }}
                  disabled={!clips.length}
                >
                  Delete All
                </button>
              </div>
            </div>

            <div style={{ height: 10 }} />

            {!clips.length ? (
              <div style={styles.hint}>No clips yet. Use “Add Clips”.</div>
            ) : (
              <div style={{ display: "grid", gap: 8 }}>
                {clips.map((c) => (
                  <div
                    key={c.id}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 10,
                      padding: 10,
                      borderRadius: 12,
                      border: "1px solid #1b2332",
                      background: "#0c121b",
                    }}
                  >
                    <div style={{ overflow: "hidden" }}>
                      <div style={{ fontSize: 12, fontWeight: 900, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                        {c.name}
                      </div>
                      <div style={{ fontSize: 11, color: "#9db0c8" }}>{new Date(c.createdAt).toLocaleString()}</div>
                    </div>

                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      <button style={styles.btn(mainId === c.id)} onClick={() => setMainId(c.id)}>Set Main</button>
                      <button style={styles.btn(ghostId === c.id)} onClick={() => setGhostId(c.id)}>Set Ghost</button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div style={styles.card}>
            <div style={{ fontWeight: 900, fontSize: 13, marginBottom: 8 }}>How to get Score working (fast)</div>
            <ol style={{ margin: 0, paddingLeft: 18, color: "#cfe0f3", fontSize: 12, lineHeight: 1.5 }}>
              <li>Select a Main clip.</li>
              <li>Hit Play for 1–3 seconds.</li>
              <li>Checkpoints should auto-fill.</li>
              <li>If they don’t, scrub to each point and click “Set Main = Now”.</li>
              <li>Then click “Score Session”.</li>
            </ol>
          </div>
        </div>
      </div>

      {/* SCORE MODAL */}
      {scoreOpen && scoreReport && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(0,0,0,0.72)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 16,
            zIndex: 50,
          }}
          onMouseDown={() => setScoreOpen(false)}
        >
          <div
            style={{
              width: "min(920px, 100%)",
              background: "#0b0f16",
              border: "1px solid #1b2332",
              borderRadius: 16,
              padding: 14,
              boxShadow: "0 20px 60px rgba(0,0,0,0.6)",
            }}
            onMouseDown={(e) => e.stopPropagation()}
          >
            <div style={{ display: "flex", justifyContent: "space-between", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
              <div style={{ fontWeight: 900, fontSize: 14 }}>
                Written Evaluation — {scoreReport.mode.toUpperCase()} (Overall {scoreReport.overall}/100)
              </div>
              <button
                style={{
                  padding: "8px 10px",
                  borderRadius: 10,
                  border: "1px solid #2a354a",
                  background: "#0c121b",
                  color: "#e9eef5",
                  cursor: "pointer",
                  fontSize: 12,
                  fontWeight: 700,
                }}
                onClick={() => setScoreOpen(false)}
              >
                Close
              </button>
            </div>

            <div style={{ height: 10 }} />

            <div style={{ display: "grid", gridTemplateColumns: "repeat(5, minmax(0, 1fr))", gap: 10 }}>
              <MetricCard label="Posture" value={`${scoreReport.subs.posture}/100`} hint="Tilt control" />
              <MetricCard label="Stability" value={`${scoreReport.subs.stability}/100`} hint="Head drift" />
              <MetricCard label="Sequencing" value={`${scoreReport.subs.sequencing}/100`} hint="Separation peak" />
              <MetricCard label="Efficiency" value={`${scoreReport.subs.efficiency}/100`} hint="Hand path" />
              <MetricCard label="Power" value={`${scoreReport.subs.power}/100`} hint="Sep + stride proxy" />
            </div>

            <div style={{ height: 10 }} />

            <div style={{ fontSize: 12, color: "#cfe0f3", fontWeight: 900 }}>Top Fixes</div>
            <ul style={{ marginTop: 6, color: "#e9eef5", fontSize: 12, lineHeight: 1.45 }}>
              {scoreReport.topFixes.map((f, i) => <li key={i}>{f}</li>)}
            </ul>

            <div style={{ height: 10 }} />

            <div style={{ fontSize: 12, color: "#cfe0f3", fontWeight: 900 }}>Notes</div>
            <ul style={{ marginTop: 6, color: "#e9eef5", fontSize: 12, lineHeight: 1.45 }}>
              {scoreReport.notes.map((n, i) => <li key={i}>{n}</li>)}
            </ul>

            <div style={{ marginTop: 10, fontSize: 11, color: "#9db0c8" }}>
              These are 2D landmark proxies. Next phase adds smoothing, confidence gating, brace, arm slot, and timing peaks.
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
