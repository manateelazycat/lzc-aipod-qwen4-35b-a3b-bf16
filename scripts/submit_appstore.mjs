#!/usr/bin/env node
// Formal LazyCat Appstore submission helper for cloud.lazycat.aipod.qwen4-35b-a3b-bf16.
// Reads the existing lzc-cli credential in memory only; never persists tokens to disk.
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

function resolveLzcCliBin() {
  try {
    const resolved = execFileSync('which', ['lzc-cli'], { encoding: 'utf8' }).trim();
    if (resolved) return fs.realpathSync(resolved);
  } catch {}
  return fs.realpathSync(path.join(os.homedir(), '.npm-global/bin/lzc-cli'));
}

const ROOT = path.resolve(import.meta.dirname, '..');
const LZC_BIN = resolveLzcCliBin();
const CLI_ROOT = path.resolve(path.dirname(LZC_BIN), '..');

const { default: env } = await import(pathToFileURL(path.join(CLI_ROOT, 'lib/config/env.js')));
const { Publish } = await import(pathToFileURL(path.join(CLI_ROOT, 'lib/appstore/publish.js')));

const token = env.get('token');
if (!token) throw new Error('Existing lzc-cli appstore login token is required');

const API_BASE = 'https://appstore.api.lazycat.cloud/api/v3/developer';
const PKG = 'cloud.lazycat.aipod.qwen4-35b-a3b-bf16';
const VERSION = '0.1.8';
const LPK_PATH = path.join(ROOT, `dist/${PKG}-v${VERSION}.lpk`);
const RECEIPT_PATH = path.join(ROOT, `docs/appstore-submission-${VERSION}.json`);

const CHANGELOGS = {
  zh: fs.readFileSync(path.join(ROOT, 'changelog.txt'), 'utf8').trim(),
  en: fs.readFileSync(path.join(ROOT, 'en_changelog.txt'), 'utf8').trim(),
};

for (const [lang, body] of Object.entries(CHANGELOGS)) {
  const lines = body ? body.split(/\r?\n/) : [];
  if (lines.length === 0 || lines.length > 10) {
    throw new Error(`Invalid ${lang} changelog line count (${lines.length}); expected 1..10 lines`);
  }
}

const INFOS_BASE = {
  zh: {
    name: 'Qwen 4 35B A3B TP2',
    brief: '双台懒猫 AI 算力舱（2 × AGX Thor）100GbE 光口 TMR 零拷贝 TP=2 多模态大模型，可选满血 BF16、满血 BF16 未审查版（最高 3M）或优化版 NVFP4 未审查版（最高 4M 超长上下文）',
    description:
      'Qwen 4 35B A3B TP2 面向两台 128GB 懒猫 AI 算力舱（2 × NVIDIA AGX Thor T5000）深度优化，基于 4×25GbE（100GbE）光口 TMR 零拷贝 RDMA 与 DFlash2 投机解码，部署时可在参数中自由选择三种双机版本：\n' +
      '- 满血 BF16 双机版（零量化）：全链路 100% BF16 无损推理，支持 3M 上下文（3.37M KV 池），单流代码 98.6 TPS，4 并发 292.0 TPS\n' +
      '- 满血 BF16 未审查双机版（全精度）：保持零量化 BF16 无损数学与代码精度，合入轻量未审查与多语补丁，极低误拒\n' +
      '- NVFP4 未审查双机版（高速优化）：内置轻量未审查与多语补丁、硬件视频加速与更低内存占用，支持最高 4M 超长上下文（3M 上下文单机常驻约 72 GiB），16 并发稳定高吞吐\n' +
      '- 原生支持图文/视频多模态输入、Thinking 思考链与工具调用，深度集成 AI Pod 模型广场一键部署、OpenAI 兼容 API、Pi Agent 配置与 /metrics Token 统计\n',
    keywords: 'Qwen4,BF16,NVFP4,Uncensored,TP2,TMR,DFlash2,3M,4M,AGX Thor,AI Pod,多模态,大模型',
    source: 'https://github.com/manateelazycat/lzc-aipod-qwen4-35b-a3b-bf16',
    source_author: 'AI Pod',
  },
  en: {
    name: 'Qwen 4 35B A3B TP2',
    brief: 'Dual NVIDIA AGX Thor 100GbE optical TMR zero-copy TP=2 multimodal LLM with selectable full-precision BF16, BF16 Uncensored (up to 3M), or optimized NVFP4 Uncensored variant (up to 4M context)',
    description:
      'Qwen 4 35B A3B TP2 is engineered for two 128GB LazyCat AI Pods (2 × NVIDIA AGX Thor T5000) over 4×25GbE (100GbE) optical TMR zero-copy RDMA and DFlash2 speculative decoding, letting you choose between three dual-node variants in deployment parameters:\n' +
      '- Full-precision BF16 TP=2 (unquantized): 100% unquantized BF16 precision up to 3M context (3.37M KV pool), 98.6 TPS single-stream code, 292.0 TPS at 4-way concurrency\n' +
      '- Full-precision BF16 Uncensored TP=2: keeps full unquantized BF16 math/coding fidelity with lightweight uncensored & multilingual adaptation and minimal false refusals\n' +
      '- Optimized NVFP4 Uncensored TP=2: lower memory footprint (~72 GiB/node at 3M), supports up to 4M ultra-long context and 16-way concurrency with built-in uncensored & multilingual light adapter and hardware video acceleration\n' +
      '- Native multimodal understanding, thinking reasoning, tool calling, OpenAI-compatible API, Pi Agent config, and /metrics token statistics\n',
    keywords: 'Qwen4,BF16,NVFP4,Uncensored,TP2,TMR,DFlash2,3M,4M,AGX Thor,AI Pod,Multimodal,LLM',
    source: 'https://github.com/manateelazycat/lzc-aipod-qwen4-35b-a3b-bf16',
    source_author: 'AI Pod',
  },
};

function sha256Hex(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

async function apiCall(route, method = 'GET', body) {
  const headers = { 'X-User-Token': token };
  if (body && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(body);
  }
  const resp = await fetch(API_BASE + route, {
    method,
    headers,
    body,
    signal: AbortSignal.timeout(300_000),
  });
  const text = await resp.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error(`Appstore ${method} ${route}: HTTP ${resp.status} non-JSON response`);
  }
  if (!resp.ok) {
    const safeMsg = String(data.message ?? data.error ?? text).replaceAll(token, '[REDACTED]').slice(0, 600);
    throw new Error(`Appstore ${method} ${route}: HTTP ${resp.status} ${safeMsg}`);
  }
  return data;
}

if (!(await Publish.preCheck(LPK_PATH))) {
  throw new Error('Official Publish.preCheck failed for LPK');
}

const lpkBytes = fs.readFileSync(LPK_PATH);
const lpkSha = sha256Hex(lpkBytes);
console.log(`LPK verified preCheck OK: size=${lpkBytes.length} sha256=${lpkSha}`);

const screenshots = [
  { file: 'pc-1.png', mode: 'pc' },
  { file: 'pc-2.png', mode: 'pc' },
  { file: 'pc-3.png', mode: 'pc' },
  { file: 'mobile-1.png', mode: 'mobile' },
  { file: 'mobile-2.png', mode: 'mobile' },
  { file: 'mobile-3.png', mode: 'mobile' },
];

for (const item of screenshots) {
  const full = path.join(ROOT, 'screens', item.file);
  if (!fs.existsSync(full)) throw new Error(`Missing screenshot: ${full}`);
}

const receipt = fs.existsSync(RECEIPT_PATH)
  ? JSON.parse(fs.readFileSync(RECEIPT_PATH, 'utf8'))
  : { package: PKG, version: VERSION, submitted: false };

const saveReceipt = () => {
  fs.mkdirSync(path.dirname(RECEIPT_PATH), { recursive: true });
  fs.writeFileSync(RECEIPT_PATH, JSON.stringify(receipt, null, 2) + '\n');
};

if (!receipt.appId) {
  const existRes = await apiCall(`/app/check/exist?package=${encodeURIComponent(PKG)}`);
  if (!existRes.exist) {
    const created = await apiCall('/app/create', 'POST', {
      package: PKG,
      language: 'zh',
      name: 'Qwen 4 35B A3B TP2',
      source: 'https://github.com/manateelazycat/lzc-aipod-qwen4-35b-a3b-bf16',
      source_author: 'AI Pod',
      kind_ids: '3',
      is_original: false,
    });
    receipt.appId = created.id ?? created.app?.id;
    console.log('Created appstore entry:', receipt.appId);
  }
  if (!receipt.appId) {
    const list = await apiCall(`/app/list?size=100&seek=${encodeURIComponent('Qwen 4')}`);
    receipt.appId = list.items?.find((x) => x.package === PKG)?.id;
  }
  if (!receipt.appId) throw new Error('Unable to resolve appId after check/create');
  saveReceipt();
}

receipt.screenshots ??= [];
for (const item of screenshots) {
  const full = path.join(ROOT, 'screens', item.file);
  const bytes = fs.readFileSync(full);
  const sha = sha256Hex(bytes);
  if (receipt.screenshots.some((x) => x.file === item.file && x.sha256 === sha && x.url)) {
    continue;
  }
  const form = new FormData();
  form.set('file', new Blob([bytes], { type: 'image/png' }), item.file);
  const up = await apiCall('/upload', 'POST', form);
  if (!up.url) throw new Error(`Screenshot upload missing url for ${item.file}`);
  receipt.screenshots = receipt.screenshots.filter((x) => x.file !== item.file);
  receipt.screenshots.push({ file: item.file, mode: item.mode, size: bytes.length, sha256: sha, url: up.url });
  saveReceipt();
  console.log(`Uploaded screenshot ${item.file} -> ${up.url}`);
}

const pcPaths = receipt.screenshots.filter((x) => x.mode === 'pc').map((x) => x.url);
const mobPaths = receipt.screenshots.filter((x) => x.mode === 'mobile').map((x) => x.url);

if (!receipt.upload || receipt.lpkSha256 !== lpkSha) {
  const form = new FormData();
  form.set('file', new Blob([lpkBytes], { type: 'application/octet-stream' }), path.basename(LPK_PATH));
  const upLpk = await apiCall('/app/lpk/upload', 'POST', form);
  if (upLpk.package !== PKG || upLpk.version !== VERSION || upLpk.sha256 !== lpkSha) {
    throw new Error(`Uploaded LPK mismatch: got ${JSON.stringify(upLpk)}`);
  }
  receipt.upload = upLpk;
  receipt.lpkSha256 = lpkSha;
  receipt.lpkBytes = lpkBytes.length;
  saveReceipt();
  console.log(`Uploaded LPK: pkg_path=${upLpk.url}`);
}

const infos = ['zh', 'en'].map((lang) => ({
  language: lang,
  ...INFOS_BASE[lang],
  support_pc: true,
  support_mobile: true,
  screenshot_pc_paths: pcPaths,
  screenshot_mobile_paths: mobPaths,
}));

if (!receipt.submitted || !receipt.reviewId) {
  const up = receipt.upload;
  const payload = {
    version: {
      package: PKG,
      name: VERSION,
      icon_path: up.iconPath,
      pkg_path: up.url,
      pkg_hash: lpkSha,
      unsupported_platforms: up.unsupportedPlatforms,
      min_os_version: up.minOsVersion,
      lpk_size: up.lpkSize,
      image_size: up.imageSize,
      changelogs: CHANGELOGS,
    },
    infos,
    category_ids: [27],
    kind_ids: '3',
  };
  const revResp = await apiCall(`/app/${encodeURIComponent(PKG)}/review/create`, 'POST', payload);
  let revId = revResp.id ?? revResp.review?.id;
  if (!revId) {
    const appInfo = await apiCall(`/app/${receipt.appId}`);
    revId = appInfo.review?.id;
  }
  if (!revId) throw new Error(`review/create did not yield reviewId: ${JSON.stringify(revResp)}`);
  receipt.reviewId = revId;
  receipt.submitted = true;
  receipt.submittedAt = new Date().toISOString();
  saveReceipt();
}

const actual = await apiCall(`/review/${receipt.reviewId}`);
if (
  actual.app?.package !== PKG ||
  actual.version?.name !== VERSION ||
  actual.version?.pkg_hash !== lpkSha ||
  !(actual.status >= 0)
) {
  throw new Error(`Server review readback mismatch: ${JSON.stringify({ pkg: actual.app?.package, ver: actual.version?.name, hash: actual.version?.pkg_hash, status: actual.status })}`);
}
for (const info of infos) {
  const saved = actual.resource?.info_data?.[info.language];
  if (
    !saved ||
    saved.description !== info.description ||
    !saved.support_pc ||
    !saved.support_mobile ||
    JSON.stringify(saved.screenshot_pc_paths) !== JSON.stringify(info.screenshot_pc_paths) ||
    JSON.stringify(saved.screenshot_mobile_paths) !== JSON.stringify(info.screenshot_mobile_paths)
  ) {
    throw new Error(`Server listing readback mismatch for ${info.language}`);
  }
}

receipt.serverReadbackVerified = true;
receipt.reviewStatus = actual.status;
receipt.changelogs = {
  zh: actual.version?.changelogs?.zh?.content,
  en: actual.version?.changelogs?.en?.content,
};
saveReceipt();
console.log(JSON.stringify({
  package: PKG,
  version: VERSION,
  appId: receipt.appId,
  reviewId: receipt.reviewId,
  reviewStatus: receipt.reviewStatus,
  lpkSha256: lpkSha,
  serverReadbackVerified: true,
}, null, 2));
