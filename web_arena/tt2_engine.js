(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.TT2Engine = factory();
  }
}(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const COLS = 9;
  const ROWS = 6;
  const CELL = 90;
  const W = COLS * CELL; // 810
  const H = ROWS * CELL; // 540
  const WALL_HALF = 2.4;

  const TANK_RADIUS = 13;
  const TANK_SPEED = 1.75;
  const TANK_BACK_SPEED = 1.25;
  const ROT_SPEED = 0.052;
  const BULLET_SPEED = 2.85;
  const BULLET_RADIUS = 3.1;
  const BULLET_LIFETIME = 450;
  const BULLET_ARM_FRAMES = 22;
  const FIRE_COOLDOWN = 18;
  const MAX_CLIP = 5;

  function mulberry32(a) {
    return function () {
      let t = (a += 0x6D2B79F5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function generateMaze(seed) {
    const rng = mulberry32(seed | 0);
    const hWalls = Array.from({ length: ROWS + 1 }, () => Array(COLS).fill(true));
    const vWalls = Array.from({ length: ROWS }, () => Array(COLS + 1).fill(true));
    const vis = Array.from({ length: ROWS }, () => Array(COLS).fill(false));

    const sr0 = Math.floor(rng() * ROWS);
    const sc0 = Math.floor(rng() * COLS);
    const stack = [[sr0, sc0]];
    vis[sr0][sc0] = true;

    while (stack.length > 0) {
      const [r, c] = stack[stack.length - 1];
      const nbrs = [];
      if (r > 0 && !vis[r - 1][c]) nbrs.push([r - 1, c, 0]);
      if (r < ROWS - 1 && !vis[r + 1][c]) nbrs.push([r + 1, c, 1]);
      if (c > 0 && !vis[r][c - 1]) nbrs.push([r, c - 1, 2]);
      if (c < COLS - 1 && !vis[r][c + 1]) nbrs.push([r, c + 1, 3]);
      if (nbrs.length === 0) {
        stack.pop();
        continue;
      }
      const [nr, nc, dir] = nbrs[Math.floor(rng() * nbrs.length)];
      if (dir === 0) hWalls[r][c] = false;
      else if (dir === 1) hWalls[r + 1][c] = false;
      else if (dir === 2) vWalls[r][c] = false;
      else vWalls[r][c + 1] = false;
      vis[nr][nc] = true;
      stack.push([nr, nc]);
    }

    // Open ~22% internal walls so corridors form authentic ricochet loops
    for (let r = 1; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        if (hWalls[r][c] && rng() < 0.22) hWalls[r][c] = false;
      }
    }
    for (let r = 0; r < ROWS; r++) {
      for (let c = 1; c < COLS; c++) {
        if (vWalls[r][c] && rng() < 0.22) vWalls[r][c] = false;
      }
    }

    const wallSegs = [];
    for (let r = 0; r <= ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        if (hWalls[r][c]) {
          wallSegs.push({ x1: c * CELL, y1: r * CELL, x2: (c + 1) * CELL, y2: r * CELL, dir: "h" });
        }
      }
    }
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c <= COLS; c++) {
        if (vWalls[r][c]) {
          wallSegs.push({ x1: c * CELL, y1: r * CELL, x2: c * CELL, y2: (r + 1) * CELL, dir: "v" });
        }
      }
    }

    const adj = Array.from({ length: ROWS * COLS }, () => []);
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const id = r * COLS + c;
        if (r > 0 && !hWalls[r][c]) adj[id].push((r - 1) * COLS + c);
        if (r < ROWS - 1 && !hWalls[r + 1][c]) adj[id].push((r + 1) * COLS + c);
        if (c > 0 && !vWalls[r][c]) adj[id].push(r * COLS + (c - 1));
        if (c < COLS - 1 && !vWalls[r][c + 1]) adj[id].push(r * COLS + (c + 1));
      }
    }

    return { seed, hWalls, vWalls, wallSegs, adj };
  }

  function resolveTankWalls(pos, wallSegs) {
    const r = TANK_RADIUS;
    const minDist = r + WALL_HALF;
    let x = pos.x;
    let y = pos.y;
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < wallSegs.length; i++) {
        const s = wallSegs[i];
        let cx, cy;
        if (s.dir === "h") {
          if (Math.abs(y - s.y1) >= minDist) continue;
          cx = x < s.x1 ? s.x1 : (x > s.x2 ? s.x2 : x);
          cy = s.y1;
        } else {
          if (Math.abs(x - s.x1) >= minDist) continue;
          cx = s.x1;
          cy = y < s.y1 ? s.y1 : (y > s.y2 ? s.y2 : y);
        }
        const ex = x - cx;
        const ey = y - cy;
        const d2 = ex * ex + ey * ey;
        if (d2 < minDist * minDist) {
          if (d2 > 1e-8) {
            const d = Math.sqrt(d2);
            const push = minDist - d;
            x += (ex / d) * push;
            y += (ey / d) * push;
          } else {
            x += 0.8;
          }
        }
      }
    }
    pos.x = x < minDist ? minDist : (x > W - minDist ? W - minDist : x);
    pos.y = y < minDist ? minDist : (y > H - minDist ? H - minDist : y);
    return pos;
  }

  function stepBulletPoint(x, y, vx, vy, wallSegs) {
    const nx = x + vx;
    const ny = y + vy;
    const pad = BULLET_RADIUS + WALL_HALF;
    let hitH = false;
    let hitV = false;

    for (let i = 0; i < wallSegs.length; i++) {
      const s = wallSegs[i];
      if (s.dir === "h") {
        const wy = s.y1;
        if (nx >= s.x1 - pad && nx <= s.x2 + pad) {
          if ((y - wy) * (ny - wy) <= 0 || Math.abs(ny - wy) < pad) {
            if (Math.min(x, nx) <= s.x2 + 2 && Math.max(x, nx) >= s.x1 - 2) {
              hitH = true;
            }
          }
        }
      } else {
        const wx = s.x1;
        if (ny >= s.y1 - pad && ny <= s.y2 + pad) {
          if ((x - wx) * (nx - wx) <= 0 || Math.abs(nx - wx) < pad) {
            if (Math.min(y, ny) <= s.y2 + 2 && Math.max(y, ny) >= s.y1 - 2) {
              hitV = true;
            }
          }
        }
      }
    }

    let rvx = vx;
    let rvy = vy;
    let fx = nx;
    let fy = ny;
    if (hitV) { rvx = -vx; fx = x + rvx; }
    if (hitH) { rvy = -vy; fy = y + rvy; }
    return { x: fx, y: fy, vx: rvx, vy: rvy, bounced: hitH || hitV };
  }

  // Fast analytical raycast with wall reflections (returns polyline segments)
  function traceRay(x0, y0, angle, maxDist, maxBounces, maze) {
    const segs = [];
    const wallSegs = maze.wallSegs;
    const pad = BULLET_RADIUS + WALL_HALF;
    let x = x0;
    let y = y0;
    let dx = Math.cos(angle);
    let dy = Math.sin(angle);
    let rem = maxDist;
    let totalT = 0;

    for (let b = 0; b <= maxBounces && rem > 1e-2; b++) {
      let bestT = rem;
      let hitDir = null;

      for (let i = 0; i < wallSegs.length; i++) {
        const s = wallSegs[i];
        if (s.dir === "h") {
          if (Math.abs(dy) < 1e-8) continue;
          const targetY = dy > 0 ? s.y1 - pad : s.y1 + pad;
          const t = (targetY - y) / dy;
          if (t > 1e-3 && t < bestT) {
            const hx = x + dx * t;
            if (hx >= s.x1 - pad && hx <= s.x2 + pad) {
              bestT = t;
              hitDir = "h";
            }
          }
        } else {
          if (Math.abs(dx) < 1e-8) continue;
          const targetX = dx > 0 ? s.x1 - pad : s.x1 + pad;
          const t = (targetX - x) / dx;
          if (t > 1e-3 && t < bestT) {
            const hy = y + dy * t;
            if (hy >= s.y1 - pad && hy <= s.y2 + pad) {
              bestT = t;
              hitDir = "v";
            }
          }
        }
      }

      const ex = x + dx * bestT;
      const ey = y + dy * bestT;
      segs.push({
        x1: x, y1: y, x2: ex, y2: ey,
        dx, dy, len: bestT,
        t0: totalT, t1: totalT + bestT,
        bounce: b,
      });
      totalT += bestT;
      rem -= bestT;
      if (!hitDir) break;
      x = ex;
      y = ey;
      if (hitDir === "h") dy = -dy;
      else dx = -dx;
    }
    return segs;
  }

  function pointToSegDistSq(px, py, x1, y1, x2, y2) {
    const vx = x2 - x1;
    const vy = y2 - y1;
    const len2 = vx * vx + vy * vy;
    if (len2 < 1e-9) return { d2: (px - x1) * (px - x1) + (py - y1) * (py - y1), u: 0 };
    let u = ((px - x1) * vx + (py - y1) * vy) / len2;
    if (u < 0) u = 0;
    else if (u > 1) u = 1;
    const cx = x1 + u * vx;
    const cy = y1 + u * vy;
    const dx = px - cx;
    const dy = py - cy;
    return { d2: dx * dx + dy * dy, u };
  }

  function computeBFSFrom(maze, goalR, goalC) {
    const n = ROWS * COLS;
    const dist = new Int16Array(n);
    dist.fill(-1);
    const gr = Math.max(0, Math.min(ROWS - 1, goalR));
    const gc = Math.max(0, Math.min(COLS - 1, goalC));
    const gId = gr * COLS + gc;
    dist[gId] = 0;
    const q = [gId];
    let head = 0;
    const adj = maze.adj;
    while (head < q.length) {
      const cur = q[head++];
      const d = dist[cur] + 1;
      const nbrs = adj[cur];
      for (let i = 0; i < nbrs.length; i++) {
        const nxt = nbrs[i];
        if (dist[nxt] === -1) {
          dist[nxt] = d;
          q.push(nxt);
        }
      }
    }
    return dist;
  }

  function bfsNextCell(maze, sr, sc, distToGoal) {
    const r0 = Math.max(0, Math.min(ROWS - 1, sr));
    const c0 = Math.max(0, Math.min(COLS - 1, sc));
    const id = r0 * COLS + c0;
    const curD = distToGoal[id];
    if (curD <= 0) return null;
    const nbrs = maze.adj[id];
    let bestId = -1;
    let bestD = curD;
    for (let i = 0; i < nbrs.length; i++) {
      const nid = nbrs[i];
      if (distToGoal[nid] >= 0 && distToGoal[nid] < bestD) {
        bestD = distToGoal[nid];
        bestId = nid;
      }
    }
    if (bestId === -1) return null;
    return { r: Math.floor(bestId / COLS), c: bestId % COLS };
  }

  function angleDiff(target, cur) {
    let d = (target - cur + Math.PI) % (Math.PI * 2);
    if (d < 0) d += Math.PI * 2;
    return d - Math.PI;
  }

  class TT2Match {
    constructor(fighterDefs, options = {}) {
      this.fighterDefs = fighterDefs;
      this.maxGames = options.maxGames || 50;
      this.baseSeed = options.baseSeed || 460;
      this.maxRoundFrames = options.maxRoundFrames || 3600;
      this.gameNum = 1;
      this.fighters = fighterDefs.map((def, idx) => ({
        idx,
        id: def.id,
        name: def.name,
        color: def.color,
        isHuman: !!def.isHuman,
        controller: def.createBot ? def.createBot({ idx, id: def.id, name: def.name, color: def.color }) : null,
        wins: 0,
        kills: 0,
        selfKills: 0,
        survivalSum: 0,
        decisionsMs: 0,
        decisionsCount: 0,
      }));
      this.startRound(this.baseSeed);
    }

    startRound(seed) {
      this.mazeSeed = seed != null ? seed : (100 + Math.floor(Math.random() * 900));
      this.maze = generateMaze(this.mazeSeed);
      this.bullets = [];
      this.roundFrames = 0;
      this.finishCountdown = -1;
      this.roundEnded = false;
      this.winnerIdx = null;
      this.lastEvents = [];

      const rng = mulberry32(this.mazeSeed * 7919 + this.gameNum * 101);
      const cells = [];
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) cells.push([r, c]);
      }
      for (let i = cells.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = cells[i]; cells[i] = cells[j]; cells[j] = tmp;
      }

      this.tanks = this.fighters.map((f, idx) => {
        const [r, c] = cells[idx % cells.length];
        return {
          idx,
          id: f.id,
          name: f.name,
          color: f.color,
          isHuman: f.isHuman,
          x: (c + 0.5) * CELL + (rng() - 0.5) * 16,
          y: (r + 0.5) * CELL + (rng() - 0.5) * 16,
          angle: rng() * Math.PI * 2,
          vx: 0,
          vy: 0,
          alive: true,
          cooldown: Math.floor(rng() * 8),
          shotsFired: 0,
          survivedFrames: 0,
        };
      });

      for (const f of this.fighters) {
        if (f.controller && typeof f.controller.onRoundStart === "function") {
          f.controller.onRoundStart(this.maze, this.tanks[f.idx]);
        }
      }
    }

    getReadonlyState(meIdx) {
      return {
        roundFrames: this.roundFrames,
        maze: this.maze,
        tanks: this.tanks,
        bullets: this.bullets,
        meIdx,
      };
    }

    step(humanAction = null) {
      if (this.roundEnded) return { done: true, winnerIdx: this.winnerIdx, events: [] };
      this.roundFrames++;
      this.lastEvents = [];

      const actions = new Array(this.tanks.length);
      for (let i = 0; i < this.tanks.length; i++) {
        const tk = this.tanks[i];
        if (!tk.alive) { actions[i] = null; continue; }
        tk.survivedFrames = this.roundFrames;
        if (tk.cooldown > 0) tk.cooldown--;

        if (tk.isHuman && humanAction) {
          actions[i] = humanAction;
        } else if (this.fighters[i].controller) {
          const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
          const a = this.fighters[i].controller.act(tk, this.getReadonlyState(i), helpers);
          const dt = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
          this.fighters[i].decisionsMs += dt;
          this.fighters[i].decisionsCount += 1;
          actions[i] = a || { rot: 0, mov: 0, shoot: false };
        } else {
          actions[i] = { rot: 0, mov: 0, shoot: false };
        }
      }

      for (let i = 0; i < this.tanks.length; i++) {
        const tk = this.tanks[i];
        const act = actions[i];
        if (!tk.alive || !act) continue;
        const rot = act.rot > 0 ? 1 : (act.rot < 0 ? -1 : 0);
        const mov = act.mov > 0 ? 1 : (act.mov < 0 ? -1 : 0);
        const prevX = tk.x, prevY = tk.y;

        tk.angle += rot * ROT_SPEED;
        const spd = mov > 0 ? TANK_SPEED : (mov < 0 ? -TANK_BACK_SPEED : 0);
        tk.x += Math.cos(tk.angle) * spd;
        tk.y += Math.sin(tk.angle) * spd;
        resolveTankWalls(tk, this.maze.wallSegs);
        tk.vx = tk.x - prevX;
        tk.vy = tk.y - prevY;

        if (act.shoot && tk.cooldown <= 0) {
          let clipUsed = 0;
          for (let b = 0; b < this.bullets.length; b++) {
            if (this.bullets[b].ownerIdx === tk.idx) clipUsed++;
          }
          if (clipUsed < MAX_CLIP) {
            this.bullets.push({
              x: tk.x + Math.cos(tk.angle) * (TANK_RADIUS + 4),
              y: tk.y + Math.sin(tk.angle) * (TANK_RADIUS + 4),
              vx: Math.cos(tk.angle) * BULLET_SPEED,
              vy: Math.sin(tk.angle) * BULLET_SPEED,
              ownerIdx: tk.idx,
              age: 0,
              bounces: 0,
            });
            tk.cooldown = FIRE_COOLDOWN;
            tk.shotsFired++;
          }
        }
      }

      for (let i = this.bullets.length - 1; i >= 0; i--) {
        const b = this.bullets[i];
        b.age++;
        if (b.age > BULLET_LIFETIME) {
          this.bullets.splice(i, 1);
          continue;
        }
        const res = stepBulletPoint(b.x, b.y, b.vx, b.vy, this.maze.wallSegs);
        b.x = res.x; b.y = res.y; b.vx = res.vx; b.vy = res.vy;
        if (res.bounced) b.bounces++;

        for (let t = 0; t < this.tanks.length; t++) {
          const tk = this.tanks[t];
          if (!tk.alive) continue;
          if (tk.idx === b.ownerIdx && b.age < BULLET_ARM_FRAMES) continue;
          const dx = b.x - tk.x;
          const dy = b.y - tk.y;
          const hitR = TANK_RADIUS + BULLET_RADIUS;
          if (dx * dx + dy * dy < hitR * hitR) {
            tk.alive = false;
            this.fighters[tk.idx].survivalSum += this.roundFrames;
            if (b.ownerIdx === tk.idx) {
              this.fighters[tk.idx].selfKills++;
            } else {
              this.fighters[b.ownerIdx].kills++;
            }
            this.lastEvents.push({ type: "kill", x: tk.x, y: tk.y, color: tk.color, victimIdx: tk.idx, killerIdx: b.ownerIdx });
            this.bullets.splice(i, 1);
            break;
          }
        }
      }

      let aliveCount = 0;
      let lastAliveIdx = -1;
      for (let i = 0; i < this.tanks.length; i++) {
        if (this.tanks[i].alive) {
          aliveCount++;
          lastAliveIdx = i;
        }
      }

      if (aliveCount <= 1 && this.finishCountdown < 0) {
        this.finishCountdown = 110;
      } else if (this.roundFrames >= this.maxRoundFrames && this.finishCountdown < 0) {
        this.finishCountdown = 0;
      }

      if (this.finishCountdown > 0) {
        this.finishCountdown--;
      } else if (this.finishCountdown === 0) {
        this.roundEnded = true;
        if (aliveCount === 1) {
          this.winnerIdx = lastAliveIdx;
          this.fighters[lastAliveIdx].wins++;
          this.fighters[lastAliveIdx].survivalSum += this.roundFrames;
        } else {
          this.winnerIdx = null;
          for (const tk of this.tanks) {
            if (tk.alive) this.fighters[tk.idx].survivalSum += this.roundFrames;
          }
        }
        return { done: true, winnerIdx: this.winnerIdx, events: this.lastEvents };
      }

      return { done: false, winnerIdx: null, events: this.lastEvents };
    }
  }

  const helpers = {
    COLS, ROWS, CELL, W, H,
    TANK_RADIUS, TANK_SPEED, TANK_BACK_SPEED, ROT_SPEED,
    BULLET_SPEED, BULLET_RADIUS, BULLET_LIFETIME, BULLET_ARM_FRAMES,
    FIRE_COOLDOWN, MAX_CLIP,
    resolveTankWalls,
    stepBulletPoint,
    traceRay,
    pointToSegDistSq,
    computeBFSFrom,
    bfsNextCell,
    angleDiff,
  };

  return { ...helpers, generateMaze, TT2Match };
}));
