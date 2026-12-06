"""Embed the frozen Stage 4D dodge-master actor in the single-file arena and verify the result.

From the parent directory, using the project's Python environment:
    python -B -m tt2_universal.export_web_nn
    python -B -m tt2_universal.export_web_nn --verify

The second command checks the installed HTML without writing any files.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "tt2_universal"

from .checkpoint import load_checkpoint
from .obs_v2 import META_DIM, OBS_V2_FLAT_DIM, unpack_seat_packet


ROOT = Path(__file__).resolve().parent
HTML = ROOT.parent / "AI坦克动荡2_9人混战.html"
BRIDGE = ROOT / "bridge_unified.js"
CHAMPION = ROOT / "runs/ppo_v1/stage4d_dodge_v1/latest_ppo_v1.pt"
SHA256 = "ea5a64149d4a2e44be7eb44f8afce34e6028849665b44d2dd5c88f393fc001b0"
ACTOR_PARAMS = 916_680


def require(condition, message):
    if not condition:
        raise ValueError(message)


def champion():
    with CHAMPION.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    require(digest == SHA256, f"Unexpected champion SHA-256: {digest}")
    model, payload = load_checkpoint(CHAMPION, map_location="cpu")
    require(payload["training_meta"]["extra"]["update"] == 2100, "Expected update 2100")
    return model.eval()


def pack_actor(model):
    manifest, data = [], bytearray()
    for name, tensor in model.state_dict().items():
        if name.startswith("critic."):
            continue
        values = tensor.detach().cpu().numpy().astype("<f2", order="C")
        require(np.isfinite(values).all(), f"Non-finite FP16 parameters in {name}")
        # Both offset and length are in FP16 elements, in contiguous row-major order.
        manifest.append(dict(name=name, shape=list(values.shape), offset=len(data) // 2,
                             length=values.size))
        data.extend(values.tobytes())
    require(len(manifest) == 97 and len(data) == 2 * ACTOR_PARAMS, "Unexpected actor layout")
    return json.dumps(manifest, separators=(",", ":")), base64.b64encode(data).decode("ascii")


def replace_once(source, before, after):
    require(source.count(before) == 1, f"Expected exactly one source anchor: {before[:95]!r}")
    return source.replace(before, after, 1)


def section(source, start, end):
    """Extract an anchored, half-open source span. Fail if the source layout changes."""
    require(source.count(start) == 1, f"Missing or ambiguous start: {start!r}")
    tail = source[source.index(start):]
    require(end in tail, f"Missing end after {start!r}: {end!r}")
    return tail[:tail.index(end)]


def observer_js():
    """Reuse the bridge's geometry, cache layout, and feature expressions verbatim."""
    bridge = BRIDGE.read_text(encoding="utf-8")
    constants = section(bridge, "const MAX_PLAYERS =", "function computeSeatRanks")
    geometry = section(bridge, "function tankNavigation(", "function writeValues(")
    cache = section(bridge, "    this.bfsAll = maze.adj.map", "    this.clearEvents();")
    clipping = section(bridge, "function writeValues(", "class UnifiedMatch")
    clipping = replace_once(clipping, "offset = buffer.writeFloatLE(", "buffer[offset++] = ")
    clipping = replace_once(clipping, ": finite, offset);", ": finite;")
    geometry_features = section(bridge, "    const cos = Math.cos(me.angle);", "    const deathFrame =")
    features_start = "    offset = writeValues(buffer, offset, [\n      me.x / E.W"
    features = section(bridge, features_start, "    return offset;")
    for who in ("me", "enemy"):
        features = replace_once(features, who + ".cooldown / E.FIRE_COOLDOWN",
                                f"cooldown({who}) / E.FIRE_COOLDOWN")
    for kind, width in (("enemy", 18), ("bullet", 11)):
        features = replace_once(features, f"- {kind}Count) * {width} * 4",
                                f"- {kind}Count) * {width}")
        features = replace_once(features, f"offset = buffer.writeFloatLE(Number(i < {kind}Count), offset)",
                                f"buffer[offset++] = Number(i < {kind}Count)")
    return constants + geometry + clipping + """
class RoundObserver {
  constructor(maze) {
    this.match = { maze };
""" + cache + """  }

  read(me, state) {
    const { maze, tanks, bullets, maxRoundFrames, finishCountdown } = state;
    const roundFrames = state.preRoundFrames ?? state.roundFrames;
    const cooldown = tank => state.preCooldowns?.[tank.idx] ?? tank.cooldown;
    const alive = tanks.filter(tank => tank.alive);
    const clips = tanks.map(() => 0);
    for (const bullet of bullets) clips[bullet.ownerIdx]++;
    // New storage also zeroes all masked rows left unwritten by the bridge.
    const buffer = new Float32Array(OBS_DIM);
    let offset = 0;
""" + geometry_features + features + """    return buffer;
  }
}
"""


ACTOR_JS = r"""
(() => {
  "use strict";
  const E = window.TT2Engine;
  // Tensor offsets and lengths count FP16 elements, starting from zero.
  const manifest = __MANIFEST__;
  const payload = "__PAYLOAD__";
  let sharedActor;

__OBSERVER__

  function decodeWeights() {
    const binary = atob(payload);
    const values = new Float32Array(binary.length / 2);
    const half = new Float32Array(65536);
    for (let bits = 0; bits < half.length; bits++) {
      const sign = bits & 0x8000 ? -1 : 1;
      const exp = (bits >>> 10) & 31, mantissa = bits & 1023;
      if (exp === 0) half[bits] = sign * mantissa * 2 ** -24;
      else if (exp === 31) half[bits] = mantissa ? NaN : sign * Infinity;
      else half[bits] = sign * (1024 + mantissa) * 2 ** (exp - 25);
    }
    for (let i = 0, p = 0; i < values.length; i++, p += 2) {
      values[i] = half[binary.charCodeAt(p) | (binary.charCodeAt(p + 1) << 8)];
    }
    const weights = Object.create(null);
    for (const { name, offset, length } of manifest) {
      weights[name] = values.subarray(offset, offset + length);
    }
    return weights;
  }

  function dense(weights, bias, input) {
    const width = input.length, aligned = width - width % 4;
    const out = new Float32Array(bias.length);
    for (let row = 0, p = 0; row < out.length; row++) {
      let sum = bias[row], i = 0;
      for (; i < aligned; i += 4, p += 4) {
        sum += weights[p] * input[i] + weights[p + 1] * input[i + 1]
             + weights[p + 2] * input[i + 2] + weights[p + 3] * input[i + 3];
      }
      for (; i < width; i++, p++) sum += weights[p] * input[i];
      out[row] = sum;
    }
    return out;
  }

  function silu(x) {
    for (let i = 0; i < x.length; i++) x[i] = x[i] / (1 + Math.exp(-x[i]));
    return x;
  }

  function add(a, b) {
    const out = new Float32Array(a.length);
    for (let i = 0; i < out.length; i++) out[i] = a[i] + b[i];
    return out;
  }

  function concat(...parts) {
    const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    let offset = 0;
    for (const part of parts) { out.set(part, offset); offset += part.length; }
    return out;
  }

  function compileActor(w) {
    function linear(name) {
      const weight = w[name + ".weight"], bias = w[name + ".bias"];
      return x => dense(weight, bias, x);
    }
    function norm(name) {
      const gain = w[name + ".weight"], bias = w[name + ".bias"];
      return x => {
        let sum = 0, variance = 0;
        for (let i = 0; i < x.length; i++) sum += x[i];
        const mean = sum / x.length;
        for (let i = 0; i < x.length; i++) variance += (x[i] - mean) ** 2;
        const scale = 1 / Math.sqrt(variance / x.length + 1e-5);
        const out = new Float32Array(x.length);
        for (let i = 0; i < x.length; i++) out[i] = (x[i] - mean) * scale * gain[i] + bias[i];
        return out;
      };
    }
    function block(name, start = 0) {
      const project = linear(name + "." + start), normalize = norm(name + "." + (start + 1));
      return x => silu(normalize(project(x)));
    }
    function twoBlocks(name) {
      const first = block(name), second = block(name, 3);
      return x => second(first(x));
    }
    function attention(name) {
      const projectQ = linear(name + ".q_proj"), projectK = linear(name + ".k_proj");
      const projectV = linear(name + ".v_proj"), output = linear(name + ".out_proj");
      const empty = w[name + ".empty_token"];
      return (queries, tokens) => {
        if (!tokens.length) return queries.map(() => empty);
        if (tokens.length === 1) {
          const only = output(projectV(tokens[0])); // softmax over one valid key is exactly one
          return queries.map(() => only);
        }
        const keys = tokens.map(projectK), values = tokens.map(projectV);
        return queries.map(query => {
          const q = projectQ(query), context = new Float32Array(128);
          const scores = new Float32Array(tokens.length);
          for (let base = 0; base < 128; base += 32) {
            let max = -Infinity;
            for (let t = 0; t < keys.length; t++) {
              let dot = 0;
              for (let d = base; d < base + 32; d++) dot += q[d] * keys[t][d];
              scores[t] = dot / Math.sqrt(32);
              max = Math.max(max, scores[t]);
            }
            let total = 0;
            for (let t = 0; t < scores.length; t++) {
              scores[t] = Math.exp(scores[t] - max);
              total += scores[t];
            }
            for (let t = 0; t < scores.length; t++) scores[t] /= total;
            for (let d = base; d < base + 32; d++) {
              let sum = 0;
              for (let t = 0; t < scores.length; t++) sum += scores[t] * values[t][d];
              context[d] = sum;
            }
          }
          return output(context);
        });
      };
    }

    const map = "self_map_encoder.";
    const self = twoBlocks(map + "self_ctx_net"), lidar = block(map + "lidar_net");
    const walls = block(map + "wall_net"), fuseMap = block(map + "map_fuse");
    const fuseEgo = block(map + "ego_fuse");
    const enemyEncoder = twoBlocks("enemy_encoder.net"), bulletEncoder = twoBlocks("bullet_encoder.net");
    const norm1 = norm("enemy_rel.norm1"), norm2 = norm("enemy_rel.norm2");
    const selfAttention = attention("enemy_rel.self_attn");
    const ffnIn = linear("enemy_rel.ffn.0"), ffnOut = linear("enemy_rel.ffn.2");

    function validRows(obs, offset, slots, width, encode) {
      const mask = offset + slots * width, out = [];
      for (let i = 0; i < slots; i++) {
        if (obs[mask + i] > 0.5) {
          const start = offset + width * i;
          out.push(encode(obs.subarray(start, start + width)));
        }
      }
      return out;
    }
    function relate(enemies) {
      if (!enemies.length) return enemies;
      const normalized = enemies.map(norm1);
      const outputs = selfAttention(normalized, normalized);
      return enemies.map((enemy, i) => {
        const residual = add(enemy, outputs[i]);
        return add(residual, ffnOut(silu(ffnIn(norm2(residual)))));
      });
    }
    function cross(kind) {
      const query = norm(kind + "_q_norm"), kv = norm(kind + "_kv_norm");
      const attend = attention(kind + "_cross_attn");
      return (ego, tokens) => add(ego, attend([query(ego)], tokens.map(kv))[0]);
    }
    const enemyCross = cross("enemy"), bulletCross = cross("bullet");
    const gruInput = block("gru_in_proj"), actor = block("actor_mlp"), head = linear("actor_head");
    const sigmoid = x => 1 / (1 + Math.exp(-x));

    return (obs, hidden) => {
      const mapEmbedding = fuseMap(concat(lidar(obs.subarray(24, 40)), walls(obs.subarray(40, 133))));
      const ego = fuseEgo(concat(self(obs.subarray(0, 24)), mapEmbedding));
      const enemies = relate(validRows(obs, 133, MAX_ENEMIES, 18, enemyEncoder));
      const bullets = validRows(obs, 285, MAX_BULLETS, 11, bulletEncoder);
      const x = gruInput(concat(ego, enemyCross(ego, enemies), bulletCross(ego, bullets)));
      const inputGates = dense(w["gru.weight_ih_l0"], w["gru.bias_ih_l0"], x);
      const hiddenGates = dense(w["gru.weight_hh_l0"], w["gru.bias_hh_l0"], hidden);
      for (let i = 0; i < 256; i++) {
        const r = sigmoid(inputGates[i] + hiddenGates[i]);
        const z = sigmoid(inputGates[256 + i] + hiddenGates[256 + i]);
        const n = Math.tanh(inputGates[512 + i] + r * hiddenGates[512 + i]);
        hidden[i] = (1 - z) * n + z * hidden[i];
      }
      return head(actor(hidden));
    };
  }

  function ensureModel() {
    if (!sharedActor) sharedActor = compileActor(decodeWeights());
    return sharedActor;
  }
  function argmax3(logits, start) {
    let best = start;
    for (let i = start + 1; i < start + 3; i++) if (logits[i] > logits[best]) best = i;
    return best - start - 1;
  }
  function createBot({ onDecision } = {}) {
    const forward = ensureModel(), hidden = new Float32Array(256);
    let observer;
    return {
      onRoundStart(maze, me) {
        hidden.fill(0);
        observer = new RoundObserver(maze);
      },
      act(me, state) {
        const obs = observer.read(me, state), logits = forward(obs, hidden);
        const action = { rot: argmax3(logits, 0), mov: argmax3(logits, 3), shoot: logits[7] > logits[6] };
        if (onDecision) onDecision(obs, logits, action);
        return action;
      }
    };
  }
  window.TT2NeuralBot = { id: "ppo_nn", name: "神经网络训练", color: "#7c3aed", createBot };
})();
"""


def build_html(original, packed):
    raw = original.decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    page = raw.replace("\r\n", "\n")
    require("window.TT2NeuralBot" not in page, "The backup must be the original pre-NN arena")

    def edit(old, new):
        nonlocal page
        page = replace_once(page, old, new)

    edit("    step(humanAction = null) {", """    step(humanAction = null) {
      this.preRoundFrames = this.roundFrames;
      this.preCooldowns = this.tanks.map(t => t.cooldown);""")
    edit("      for (const f of this.fighters) {", """      this.preRoundFrames = 0;
      this.preCooldowns = this.tanks.map(t => t.cooldown);
      for (const f of this.fighters) {""")
    edit("        roundFrames: this.roundFrames,", """        roundFrames: this.roundFrames,
        preRoundFrames: this.preRoundFrames,
        preCooldowns: this.preCooldowns,
        maxRoundFrames: this.maxRoundFrames,
        finishCountdown: this.finishCountdown,""")
    manifest, payload = packed
    actor = ACTOR_JS.replace("__MANIFEST__", manifest).replace("__PAYLOAD__", payload)
    actor = actor.replace("__OBSERVER__", observer_js())
    ui = "  <script>\n    const E = window.TT2Engine;"
    edit(ui, '  <script id="tt2-neural-bot">' + actor + "  </script>\n" + ui)

    edit("setHumanMode(false)", "setMode('ai')")
    human_button = '        <button id="roleHuman" onclick="setHumanMode(true)">'
    edit(human_button, """        <button id="roleNNGpt" onclick="setMode('nn_vs_gpt')">神经网络训练 vs GPT</button>
        <button id="roleHumanNN" onclick="setMode('human_vs_nn')">玩家 vs 神经网络训练</button>
        <button id="roleHumanGpt" onclick="setMode('human_vs_gpt')">玩家 vs GPT</button>
        <button id="roleHuman" onclick="setMode('human')">""")
    edit('      <div class="tt-right">', """      <div class="tt-right">
        <span id="nnTiming" title="神经网络训练平均每次决策用时">NN — ms</span>""")
    edit("    .tt-header {\n", "    .tt-header {\n      flex-wrap: wrap;\n")
    edit("    const GOD_BOT = window.TT2GodBot;", """    const GOD_BOT = window.TT2GodBot;
    const NN_BOT = window.TT2NeuralBot;
    const HUMAN = { id: "human", name: "YOU (Human)", color: "#dc2626", isHuman: true, createBot: null };
    let mode = "ai";""")
    edit("    let roundDonePending = false;", "    let roundDonePending = false;\n    let roundTimer;")
    edit(section(page, "    function buildRoster()", "    function resetMatch()"), """    function buildRoster() {
      if (mode === "human_vs_gpt") return [GOD_BOT, HUMAN];
      const roster = [NN_BOT, GOD_BOT, ...RIVAL_DEFS.slice(0, 7)].slice(0, activeCount);
      if (humanEnabled) roster[roster.length - 1] = HUMAN;
      return roster;
    }

""")
    edit("    function resetMatch() {", """    function resetMatch() {
      clearTimeout(roundTimer);
      for (const key of Object.keys(keys)) keys[key] = false;
      Object.assign(mouse, { active: false, leftDown: false, rightDown: false, fireQueued: false });""")
    edit("    function advanceRound(fromAuto) {", """    function advanceRound(fromAuto) {
      clearTimeout(roundTimer);""")
    edit("setTimeout(() => advanceRound(true), 650);", "roundTimer = setTimeout(() => advanceRound(true), 650);")
    edit(section(page, '      document.getElementById("roleAI").classList',
                 '      document.getElementById("humanVsLabel")'), """      for (const [id, value] of [
        ["roleAI", "ai"], ["roleNNGpt", "nn_vs_gpt"], ["roleHumanNN", "human_vs_nn"], ["roleHumanGpt", "human_vs_gpt"], ["roleHuman", "human"],
      ]) {
        const button = document.getElementById(id);
        button.classList.toggle("active", mode === value);
        button.setAttribute("aria-pressed", String(mode === value));
      }
""")
    edit(section(page, "    function setPlayerCount(count)", "    function setSpeed(s)"), """    function setPlayerCount(count) {
      activeCount = count;
      if (count !== 2 && (mode === "nn_vs_gpt" || mode === "human_vs_nn" || mode === "human_vs_gpt")) {
        mode = humanEnabled ? "human" : "ai";
      }
      syncModeUI();
      resetMatch();
    }

    function setMode(nextMode) {
      mode = nextMode;
      humanEnabled = mode === "human" || mode === "human_vs_nn" || mode === "human_vs_gpt";
      if (mode === "nn_vs_gpt" || mode === "human_vs_nn" || mode === "human_vs_gpt") activeCount = 2;
      syncModeUI();
      resetMatch();
    }

""")
    edit(section(page, "      const modeTitle = humanEnabled", '      document.getElementById("headerMid")'),
         """      const modeTitle = mode === "human_vs_gpt"
        ? "1v1 · 玩家 vs GPT-6.2 Astra"
        : (activeCount === 2
          ? (humanEnabled ? "1v1 · 玩家 vs 神经网络训练" : "1v1 · 神经网络训练 vs GPT-6.2 Astra")
          : (humanEnabled ? activeCount + "人混战 · 玩家 vs " + (activeCount - 1) + " 个 AI"
                          : activeCount + "人混战 · 纯 AI 观战"));
""")
    edit("    function updateHeader() {", "    function updateHeader() {\n      updateClock();")
    edit("    function updateClock() {", """    function updateClock() {
      const nn = match.fighters.find(f => f.id === NN_BOT.id);
      const timing = document.getElementById("nnTiming");
      timing.hidden = !nn;
      if (nn) timing.textContent = "NN " +
        (nn.decisionsCount ? (nn.decisionsMs / nn.decisionsCount).toFixed(2) : "—") + " ms";""")
    edit("    resetMatch();\n    requestAnimationFrame(loop);",
         "    syncModeUI();\n    resetMatch();\n    requestAnimationFrame(loop);")
    return page.replace("\n", newline).encode("utf-8")


# Execute the page's classic scripts in Node's native JS realm. Only the DOM,
# canvas and animation scheduler are stand-ins. Game, bots and handlers are real.
VERIFY_JS = r"""
(() => {
  const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
  const [htmlPath, bridgePath, task] = process.argv.slice(2);
  const html = fs.readFileSync(htmlPath, "utf8");
  const markup = html.slice(0, html.indexOf("<script"));
  const scripts = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map(m => m[1]);
  assert.equal(scripts.length, 5, "expected engine, rivals, GPT, neural actor and UI");

  const nodes = new Map(), buttons = [], listeners = new Map();
  const canvas2d = Object.fromEntries(
    "fillRect strokeRect beginPath moveTo lineTo stroke fill arc save restore translate rotate fillText setLineDash"
      .split(" ").map(name => [name, () => {}]));
  function element(id, className = "") {
    const classes = new Set(className.split(/\s+/).filter(Boolean));
    return {
      id, style: {}, dataset: {}, attributes: {}, handlers: {}, checked: false,
      classList: { toggle(name, active) { if (active) classes.add(name); else classes.delete(name); },
                   contains(name) { return classes.has(name); } },
      setAttribute(key, value) { this.attributes[key] = value; },
      addEventListener(type, fn) { this.handlers[type] = fn; },
      getContext() { return canvas2d; },
      getBoundingClientRect() { return { left: 0, top: 0, width: 810, height: 540 }; },
    };
  }
  for (const m of markup.matchAll(/<([a-z]+)\b([^>]*)>/gi)) {
    const attr = key => (m[2].match(new RegExp('\\b' + key + '="([^"]*)"')) || [])[1];
    const id = attr("id"), isButton = m[1] === "button";
    if (!id && !isButton) continue;
    const el = element(id, attr("class"));
    if (id) nodes.set(id, el);
    if (isButton) { el.onclick = attr("onclick"); el.dataset.s = attr("data-s"); buttons.push(el); }
  }
  const el = id => { assert.ok(nodes.has(id), "missing DOM element: " + id); return nodes.get(id); };
  globalThis.document = {
    getElementById: el, querySelectorAll: query => { assert.equal(query, ".spd"); return buttons.filter(b => b.dataset.s); }
  };
  globalThis.window = globalThis;
  globalThis.self = globalThis;
  globalThis.addEventListener = (type, fn) => listeners.set(type, fn);
  globalThis.requestAnimationFrame = () => 0;
  for (const [i, script] of scripts.entries()) {
    // UMD must take its browser branch. UI declarations remain global for its inline buttons.
    const code = i < 4 ? "{ const module = undefined;\n" + script + "\n}" : script;
    vm.runInThisContext(code, { filename: htmlPath + "#script-" + i });
  }
  const engine = window.TT2Engine, neural = window.TT2NeuralBot, god = window.TT2GodBot;
  const rivals = window.TT2Rivals.RIVAL_DEFS.slice(0, 7);
  assert.deepEqual([neural.id, neural.name, neural.color], ["ppo_nn", "神经网络训练", "#7c3aed"]);
  const ui = source => vm.runInThisContext(source);
  const click = id => ui(el(id).onclick);
  const key = (type, code) => listeners.get(type)({ code, preventDefault() {} });
  const mouse = (type, x, y, button) =>
    el("ttCanvas").handlers[type]({ clientX: x, clientY: y, button, preventDefault() {} });

  function verifyUI() {
    let checked = 0;
    const modeIds = { ai: "roleAI", human: "roleHuman", nn_vs_gpt: "roleNNGpt", human_vs_nn: "roleHumanNN", human_vs_gpt: "roleHumanGpt" };
    function check(mode, count) {
      const human = mode === "human" || mode === "human_vs_nn" || mode === "human_vs_gpt";
      const expected = mode === "human_vs_gpt"
        ? [god.id, "human"]
        : [neural.id, god.id, ...rivals.map(r => r.id)].slice(0, count);
      if (human) expected[count - 1] = "human";
      const match = ui("match");
      assert.deepEqual(match.fighters.map(f => f.id), expected);
      assert.equal(match.fighters.filter(f => f.isHuman).length, Number(human));
      assert.deepEqual(ui("[mode, activeCount, humanEnabled]"), [mode, count, human]);
      for (const [value, id] of Object.entries(modeIds)) {
        assert.equal(el(id).classList.contains("active"), mode === value);
        assert.equal(el(id).attributes["aria-pressed"], String(mode === value));
      }
      for (const n of [2, 4, 9]) assert.equal(el("cnt" + n).classList.contains("active"), n === count);
      assert.equal(el("humanBanner").style.display, human ? "block" : "none");
      assert.equal(el("nnTiming").hidden, mode === "human_vs_gpt");
      if (count === 2) assert.ok(el("headerMid").innerHTML.includes(
        mode === "human_vs_gpt" ? "1v1 · 玩家 vs GPT-6.2 Astra"
          : (human ? "1v1 · 玩家 vs 神经网络训练" : "1v1 · 神经网络训练 vs GPT-6.2 Astra")));
      checked++;
    }
    check("ai", 9);
    click("cnt4"); check("ai", 4);
    click("cnt2"); check("ai", 2);
    click("roleNNGpt"); check("nn_vs_gpt", 2);
    click("cnt2"); check("nn_vs_gpt", 2);
    click("cnt9"); check("ai", 9);
    click("roleHumanGpt"); check("human_vs_gpt", 2);
    click("cnt4"); check("human", 4);
    click("roleHumanNN"); check("human_vs_nn", 2);
    click("cnt9"); check("human", 9);
    click("cnt4"); check("human", 4);
    click("cnt2"); check("human", 2);
    click("roleAI"); check("ai", 2);
    click("roleNNGpt"); click("cnt4"); check("ai", 4);
    click("roleHuman"); check("human", 4);
    click("roleHumanNN"); click("cnt4"); check("human", 4);
    click("roleHumanGpt"); check("human_vs_gpt", 2);
    click("cnt4"); check("human", 4);
    click("roleHumanNN"); check("human_vs_nn", 2);
    key("keydown", "KeyA"); key("keydown", "KeyW"); key("keydown", "Space");
    assert.deepEqual(ui("getHumanAction()"), { rot: -1, mov: 1, shoot: true });
    key("keyup", "KeyA"); key("keyup", "KeyW"); key("keyup", "Space");
    mouse("mousemove", 400, 200, 0); mouse("mousedown", 400, 200, 2); mouse("mousedown", 400, 200, 0);
    const a = ui("getHumanAction()");
    assert.equal(a.mov, -1); assert.equal(a.shoot, true);
    listeners.get("mouseup")({button: 0}); listeners.get("mouseup")({button: 2});
    el("ttCanvas").handlers.mouseleave();
    for (const b of buttons.filter(b => b.dataset.s)) {
      ui(b.onclick); assert.equal(ui("speedMul"), Number(b.dataset.s)); assert.ok(b.classList.contains("active"));
    }
    click("btnPause"); assert.ok(ui("paused")); click("btnPause"); assert.equal(ui("paused"), false);
    for (const handler of ["advanceRound(false)", "resetMatch()"]) {
      assert.ok(buttons.some(b => b.onclick === handler)); ui(handler);
    }
    el("chkRays").checked = true;
    ui("match.step(getHumanAction()); drawFrame(); updateClock();");
    assert.match(el("nnTiming").textContent, /^NN \d+\.\d{2} ms$/);
    return checked;
  }

  function parity() {
    const { UnifiedMatch, BOT_DEFS } = require(bridgePath);
    const all = [];
    function collect(players, seed, seat) {
      let series, referencePacket;
      const observed = {
        ...neural, createBot(info) {
          const bot = neural.createBot({ ...info, onDecision(obs, logits) {
            assert.equal(obs.length, 861); assert.equal(logits.length, 8);
            for (let i = 0; i < obs.length; i++) {
              const expected = referencePacket.readFloatLE((20 + i) * 4);
              const diff = Math.abs(obs[i] - expected);
              assert.ok(diff < 1e-5, series.label + " obs[" + i + "] " + obs[i] + " vs " + expected);
              series.maxDiff = Math.max(series.maxDiff, diff);
            }
            assert.ok(logits.every(Number.isFinite));
            const wire = Buffer.alloc(8 * 4);
            for (let i = 0; i < 8; i++) wire.writeFloatLE(logits[i], 4 * i);
            series.logits.push(wire);
            series.ref.push(referencePacket);
          }});
          return {
            onRoundStart: bot.onRoundStart,
            act(...args) {
              const a = bot.act(...args);
              series.actions.push([a.rot, a.mov, Number(a.shoot)]);
              return a;
            }
          };
        }
      };
      const roster = [god, ...rivals].slice(0, players - 1);
      roster.splice(seat, 0, observed);
      const match = new engine.TT2Match(roster, { baseSeed: seed, maxGames: 1 });
      const ref = new UnifiedMatch(), roles = roster.map((_, i) => i === seat ? -1 : BOT_DEFS.length - 1);
      function begin(label, roundSeed) {
        match.startRound(roundSeed);
        ref.reset(roundSeed, roles, match.maxRoundFrames, 0);
        // Reference owns its original BFS, feature code and wire writer. The live page
        // supplies the identical world, captured BEFORE TT2Match.step changes any tank.
        ref.match = match;
        series = { label, ref: [], logits: [], actions: [], maxDiff: 0 };
        all.push(series);
      }
      function snapshot() { referencePacket = ref.packet().subarray(4 * 4); }
      begin(players + "p", seed);
      for (let i = 0; i < 64; i++) {
        assert.ok(match.tanks[seat].alive, series.label + " lost test seat at frame " + i);
        snapshot();
        match.step();
      }
      assert.equal(series.actions.length, 64);
      if (players !== 9) return;
      // Reuse the same live bot across rounds: the reference resets its PyTorch GRU.
      for (const kind of ["empty", "overflow"]) {
        begin(kind, seed + (kind === "empty" ? 1 : 2));
        const me = match.tanks[seat];
        if (kind === "empty") {
          for (const tank of match.tanks) tank.alive = tank === me;
          match.finishCountdown = 31;
        } else {
          match.tanks[0].vx = 20 * engine.TANK_SPEED;
          me.vy = NaN; // exercises bridge non-finite handling, no physics step follows
          match.bullets = Array.from({ length: 52 }, (_, i) => ({
            x: me.x + i, y: me.y - i, vx: -1, vy: 1, age: i, bounces: 0, ownerIdx: i % 9,
          }));
        }
        const state = match.getReadonlyState(seat);
        delete state.preRoundFrames; delete state.preCooldowns;
        match.roundFrames = state.roundFrames = 27;
        snapshot();
        const sumMask = (start, n) => Array.from({length: n}, (_, i) =>
          referencePacket.readFloatLE(4 * (20 + start + i))).reduce((a, b) => a + b, 0);
        assert.equal(sumMask(277, 8), kind === "empty" ? 0 : 8);
        assert.equal(sumMask(813, 48), kind === "empty" ? 0 : 48);
        match.fighters[seat].controller.act(me, state);
      }
    }
    collect(2, 460, 0);
    collect(9, 462, 8); // earlier seats have already decremented cooldown when seat eight acts
    return all.map(s => ({ label: s.label, maxDiff: s.maxDiff, actions: s.actions,
      ref: Buffer.concat(s.ref).toString("base64"), logits: Buffer.concat(s.logits).toString("base64") }));
  }

  function fullGames() {
    function play(label, seeds, select, human = false) {
      select();
      const match = ui("match");
      const humanAction = ui("getHumanAction");
      let steps = 0, elapsed = 0;
      const results = [];
      for (const seed of seeds) {
        match.gameNum = 1;
        match.startRound(seed);
        const start = performance.now();
        while (!match.roundEnded) {
          const t = match.roundFrames;
          let action = null;
          if (human) {
            if (!(t % 64)) {
              key("keydown", "KeyW"); key("keydown", "KeyD"); key("keydown", "Space");
            } else if (t % 64 === 24) {
              key("keyup", "KeyW"); key("keyup", "KeyD"); key("keyup", "Space");
              mouse("mousemove", (t * 7) % 810, (t * 3) % 540, 0);
              mouse("mousedown", (t * 7) % 810, (t * 3) % 540, 0);
            } else if (t % 64 === 48) {
              listeners.get("mouseup")({button: 0});
            }
            action = humanAction();
          }
          const result = match.step(action);
          assert.equal(result.done, match.roundEnded);
          assert.ok(match.roundFrames <= match.maxRoundFrames + 111, "round failed to finish");
        }
        elapsed += performance.now() - start;
        steps += match.roundFrames;
        if (human) assert.ok(match.tanks[1].shotsFired > 0, "simulated human never fired");
        results.push(match.winnerIdx === null ? "draw" : match.fighters[match.winnerIdx].id);
      }
      const ms = elapsed / steps;
      assert.ok(match.fighters[0].decisionsCount > 0);
      assert.ok(ms < 8, label + ": mean " + ms.toFixed(4) + " ms/step is above budget");
      return { label, games: seeds.length, steps, ms, results };
    }
    return [
      play("nn_vs_gpt", Array.from({ length: 10 }, (_, i) => 460 + i), () => click("roleNNGpt")),
      play("9p", [470, 471], () => { click("roleAI"); click("cnt9"); }),
      play("human_vs_nn", [472], () => click("roleHumanNN"), true),
    ];
  }
  const result = task === "parity" ? { ui: verifyUI(), series: parity() } : fullGames();
  process.stdout.write(JSON.stringify(result));
})();
"""


def node_result(html, task):
    result = subprocess.run(
        ["node", "-", str(html.resolve()), str(BRIDGE), task], input=VERIFY_JS,
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Node exited {result.returncode}")
    return json.loads(result.stdout)


@torch.inference_mode()
def verify_parity(model, rows):
    total = matches = 0
    max_obs = max_logit = 0.0
    expected_counts = {"2p": 64, "9p": 64, "empty": 1, "overflow": 1}
    require([row["label"] for row in rows] == list(expected_counts), "Missing verification series")
    for row in rows:
        label = row["label"]
        count = expected_counts[label]
        ref = np.frombuffer(base64.b64decode(row["ref"]), dtype="<f4")
        packets = ref.reshape(count, META_DIM + OBS_V2_FLAT_DIM)
        frames = [unpack_seat_packet(packet)[0] for packet in packets]
        obs = {k: torch.from_numpy(np.stack([f[k] for f in frames])).unsqueeze(1)
               for k in frames[0]}
        # (time, batch=1, ...). PyTorch carries its own unquantized GRU through all frames.
        fp32 = model(obs).flat_logits[:, 0, :].numpy()
        js = np.frombuffer(base64.b64decode(row["logits"]), dtype="<f4").reshape(count, 8)
        actions = np.column_stack((fp32[:, :3].argmax(1) - 1, fp32[:, 3:6].argmax(1) - 1,
                                   fp32[:, 6:].argmax(1)))
        actual = np.asarray(row["actions"])
        require(actual.shape == actions.shape, f"{label}: missing live actions")
        n_match = int(np.all(actions == actual, axis=1).sum())
        diff = float(np.abs(fp32 - js).max())
        print(f"parity {label}: frames={count} max_abs_obs_diff={row['maxDiff']:.9g} "
              f"max_abs_logit_diff={diff:.9g} actions={n_match}/{count}", flush=True)
        require(row["maxDiff"] < 1e-5 and diff < 1e-2 and n_match / count >= .98,
                f"{label}: parity gate failed")
        total += count
        matches += n_match
        max_obs, max_logit = max(max_obs, row["maxDiff"]), max(max_logit, diff)
    print(f"all parity: max_abs_obs_diff={max_obs:.9g} max_abs_logit_diff={max_logit:.9g} "
          f"actions={matches}/{total} ({100 * matches / total:.2f}%)", flush=True)


def verify_page(html, model):
    parity = node_result(html, "parity")
    print(f"UI: {parity['ui']} roster/mode checks; controls and live NN timing passed", flush=True)
    verify_parity(model, parity["series"])
    for game in node_result(html, "games"):
        print(f"games {game['label']}: {game['games']}/{game['games']} complete "
              f"steps={game['steps']} avg_ms/step={game['ms']:.4f} "
              f"winners={','.join(game['results'])}", flush=True)
    print("PASS: 13 full games, 0 runtime errors", flush=True)


def publish(path, data, *, exclusive=False):
    """Publish complete bytes on the same volume. An existing backup wins any race."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix="." + path.stem + "-", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        if not exclusive:
            os.replace(tmp, path)
        elif os.name == "nt":
            os.rename(tmp, path)  # Windows rename fails if the destination already exists.
        else:
            os.link(tmp, path)
    except FileExistsError:
        if not exclusive:
            raise
    finally:
        tmp.unlink(missing_ok=True)


def run(html=HTML, *, verify_only=False):
    torch.set_num_threads(1)
    model = champion()
    packed = pack_actor(model)
    backup = html.with_name(html.stem + "_backup_pre_nn" + html.suffix)
    if not backup.exists():
        require(not verify_only, f"Pre-NN backup is missing: {backup}")
        baseline = html.read_bytes()
        build_html(baseline, packed)  # Reject an incompatible page before preserving it.
        publish(backup, baseline, exclusive=True)
    expected = build_html(backup.read_bytes(), packed)
    previous = html.read_bytes() if html.exists() else None
    changed = previous != expected
    if verify_only:
        require(not changed, "Installed HTML differs from the deterministic export of its backup")
    elif changed:
        publish(html, expected)
    try:
        require(html.read_bytes() == expected, "Published HTML differs from the generated bytes")
        print(f"champion Stage 4D U2100: sha256={SHA256}", flush=True)
        print(f"actor: tensors=97 parameters={ACTOR_PARAMS} fp16_bytes={2 * ACTOR_PARAMS} "
              f"base64_chars={len(packed[1])}", flush=True)
        print(f"HTML: bytes={len(expected)} sha256={hashlib.sha256(expected).hexdigest()}", flush=True)
        verify_page(html, model)
    except BaseException:
        # A failed first export should leave the user's playable previous page in place.
        if changed and html.exists() and html.read_bytes() == expected:
            if previous is None:
                html.unlink()
            else:
                publish(html, previous)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true", help="verify the installed page without rebuilding")
    run(verify_only=parser.parse_args().verify)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Export/verification failed: {error}")
