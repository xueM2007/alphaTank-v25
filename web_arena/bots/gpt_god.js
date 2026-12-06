(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory(require("../tt2_engine.js"));
  } else {
    root.TT2GodBot = factory(root.TT2Engine);
  }
}(typeof self !== "undefined" ? self : this, function (E) {
  "use strict";

  // All lookahead runs on private poses and trajectories.
  function createBot() {
    let aimLockAngle = null;
    let aimLockTTL = 0;
    let offenseTracks = [], nextForecast = 0, duelForecast, lastPeek = -100;
    const hitRadius = E.TANK_RADIUS + E.BULLET_RADIUS;

    const horizon = 54;
    let wallBins;
    let bulletCache = new WeakMap();
    const binSize = E.CELL / 2;
    const binCols = E.W / binSize;
    const binRows = E.H / binSize;

    function indexWalls(maze) {
      wallBins = Array.from({ length: binCols * binRows }, (_, i) => {
        const x = (i % binCols) * binSize, y = Math.floor(i / binCols) * binSize;
        // Includes possible wall pushes and the projectile's entire next step.
        return maze.wallSegs.filter(w => w.x2 >= x - 36 && w.x1 <= x + binSize + 36 &&
          w.y2 >= y - 36 && w.y1 <= y + binSize + 36);
      });
      bulletCache = new WeakMap();
    }

    function walls(x, y) {
      const c = Math.max(0, Math.min(binCols - 1, Math.floor(x / binSize)));
      const r = Math.max(0, Math.min(binRows - 1, Math.floor(y / binSize)));
      return wallBins[r * binCols + c];
    }

    function move(pos, rot, mov) {
      pos.angle += rot * E.ROT_SPEED;
      const speed = mov > 0 ? E.TANK_SPEED : mov < 0 ? -E.TANK_BACK_SPEED : 0;
      pos.x += Math.cos(pos.angle) * speed;
      pos.y += Math.sin(pos.angle) * speed;
      E.resolveTankWalls(pos, walls(pos.x, pos.y));
    }

    function forecast(b) {
      let track = bulletCache.get(b);
      if (!track) {
        const xs = new Float64Array(E.BULLET_LIFETIME + 1);
        const ys = new Float64Array(E.BULLET_LIFETIME + 1);
        let p = b;
        for (let age = b.age + 1; age <= E.BULLET_LIFETIME; age++) {
          p = E.stepBulletPoint(p.x, p.y, p.vx, p.vy, walls(p.x, p.y));
          xs[age] = p.x; ys[age] = p.y;
        }
        track = { xs, ys };
        bulletCache.set(b, track);
      }
      return track;
    }

    function nearby(me, bullets) {
      const paths = [];
      for (const b of bullets) {
        if (Math.hypot(me.x - b.x, me.y - b.y) > horizon * (E.BULLET_SPEED + E.TANK_SPEED) + 30) continue;
        const data = forecast(b);
        const start = b.ownerIdx === me.idx ? Math.max(1, E.BULLET_ARM_FRAMES - b.age) : 1;
        const end = Math.min(horizon, E.BULLET_LIFETIME - b.age);
        for (let t = start; t <= end; t++) {
          const dx = data.xs[b.age + t] - me.x, dy = data.ys[b.age + t] - me.y;
          if (dx * dx + dy * dy < (t * E.TANK_SPEED + 33) ** 2) {
            paths.push({ data, age: b.age, start, end, own: b.ownerIdx === me.idx });
            break;
          }
        }
      }
      return paths;
    }

    // At short range a freshly spawned round can hit before the next decision.
    // Also consider a rival finishing its turn toward our current position.
    function anticipate(me, enemies, paths, clips) {
      function project(e, angle, delay, margin) {
        const ax = Math.cos(angle), ay = Math.sin(angle);
        const muzzle = E.TANK_RADIUS + 4;
        const p = { x: e.x, y: e.y };
        for (let t = 0; t <= delay; t++) {
          p.x += e.vx; p.y += e.vy;
          E.resolveTankWalls(p, walls(p.x, p.y));
        }
        let b = { x: p.x + ax * muzzle, y: p.y + ay * muzzle, vx: ax * E.BULLET_SPEED, vy: ay * E.BULLET_SPEED };
        const xs = new Float64Array(horizon + 1), ys = new Float64Array(horizon + 1);
        let near = false;
        for (let t = delay + 1; t <= horizon; t++) {
          b = E.stepBulletPoint(b.x, b.y, b.vx, b.vy, walls(b.x, b.y));
          xs[t] = b.x; ys[t] = b.y;
          if ((b.x - me.x) ** 2 + (b.y - me.y) ** 2 < (t * E.TANK_SPEED + margin) ** 2) near = true;
        }
        if (near) paths.push({ data: { xs, ys }, age: 0, start: delay + 1, end: horizon, virtual: true });
      }
      for (const e of enemies) {
        const dx = me.x - e.x, dy = me.y - e.y;
        if (clips[e.idx] >= E.MAX_CLIP || dx * dx + dy * dy > 165 ** 2) continue;
        if (e.cooldown<=6) {
          const fireIn=Math.max(0,e.cooldown-(e.idx>me.idx?1:0));
          project(e,e.angle,fireIn,28);
          if(dx*dx+dy*dy<95**2 && Math.abs(E.angleDiff(Math.atan2(dy,dx),e.angle))<0.5) {
            project(e,e.angle+E.ROT_SPEED,fireIn,22);
            project(e,e.angle-E.ROT_SPEED,fireIn,22);
          }
        }
        const diff = E.angleDiff(Math.atan2(dy, dx), e.angle);
        if (Math.abs(diff) > 1.2) continue;
        const steps = Math.round(diff / E.ROT_SPEED);
        const delay = Math.max(0, e.cooldown - 1, Math.abs(steps) - 1);
        if (delay <= 19 && (steps || e.cooldown > 6)) project(e, e.angle + steps * E.ROT_SPEED, delay, 31);
      }
    }

    // Simulate legal escape lanes. A lane already swept by a live round loses
    // weight after that crossing, so the next round covers a surviving lane.
    function escapeLanes(e, bullets, frame) {
      const count = 27, steps = 30, stride = count;
      const xs = new Float32Array(count * steps), ys = new Float32Array(count * steps);
      const weights = new Float32Array(count * steps), totals = new Float32Array(steps);
      const danger = nearby(e, bullets);
      const current = Math.sign(e.vx * Math.cos(e.angle) + e.vy * Math.sin(e.angle));
      let lane = 0;
      for (const mov of [0, 1, -1]) for (const rot of [0, -1, 1]) for (const later of [0, 1, -1]) {
        const p = {x:e.x,y:e.y,angle:e.angle};
        let mass = (mov === current ? 3.5 : 1) * (rot === 0 ? 1.8 : 1) * (later === mov ? 1.6 : 1);
        let crossed = false;
        for (let t=0; t<steps*4; t++) {
          if (t % 4 === 0) {
            const j=t/4, k=j*stride+lane;
            xs[k]=p.x; ys[k]=p.y; weights[k]=mass; totals[j]+=mass;
          }
          move(p, t < 13 ? rot : 0, t < 15 ? mov : later);
          if (!crossed) for (const path of danger) {
            if (t+1 < path.start || t+1 > path.end) continue;
            const k=path.age+t+1;
            if ((p.x-path.data.xs[k])**2+(p.y-path.data.ys[k])**2 < hitRadius**2) {
              mass *= 0.035; crossed=true; break;
            }
          }
        }
        lane++;
      }
      return {idx:e.idx,x:e.x,y:e.y,xs,ys,weights,totals,count,steps,frame};
    }

    function volleyValue(pose,angle,delay,f,frame) {
      let p=barrel(pose,angle), best=-Infinity, rebounds=0;
      const age=frame-f.frame+delay;
      const minFlight=Math.max(1,Math.floor((Math.hypot(f.x-p.x,f.y-p.y)-E.TANK_SPEED*(age+4)-hitRadius)/(E.BULLET_SPEED+E.TANK_SPEED)));
      for (let t=1;t<=100;t++) {
        p=E.stepBulletPoint(p.x,p.y,p.vx,p.vy,walls(p.x,p.y));
        if (p.bounced && ++rebounds>3) break;
        if (t<minFlight || t%3!==1) continue;
        const j=Math.min(f.steps-1,Math.round((t+age)/4)), offset=j*f.count;
        if (Math.abs(p.x-f.x)>E.TANK_SPEED*(t+age+3)+hitRadius ||
            Math.abs(p.y-f.y)>E.TANK_SPEED*(t+age+3)+hitRadius) continue;
        let mass=0;
        for (let k=offset;k<offset+f.count;k++) {
          const d2=(p.x-f.xs[k])**2+(p.y-f.ys[k])**2;
          if (d2<18**2) mass+=f.weights[k]*(1-d2/550);
        }
        if (mass>0) best=Math.max(best, 118*mass/f.totals[j] + 16 - t*0.56 - delay*0.88 - rebounds*1.2);
      }
      return best;
    }

    function pickVolley(me,f,frame) {
      let best=-3, angle=null;
      for(let k=-58;k<=58;k+=2) {
        const a=me.angle+k*E.ROT_SPEED;
        const value=volleyValue(me,a,Math.abs(k),f,frame);
        if(value>best){best=value;angle=a;}
      }
      if (angle!==null) {
        const k=Math.round(E.angleDiff(angle,me.angle)/E.ROT_SPEED);
        for(const dk of [-1,1]) {
          const a=me.angle+(k+dk)*E.ROT_SPEED;
          const value=volleyValue(me,a,Math.abs(k+dk),f,frame);
          if(value>best){best=value;angle=a;}
        }
      }
      return angle;
    }

    // Choose the first input of a short maneuver. Compare when each tank
    // could line up a shot and whether our next position still has wall cover.
    function combatDrive(me,e,preferred,aim,clips,maze,frame) {
      const ex=e.x,ey=e.y, loaded=clips[e.idx]<E.MAX_CLIP;
      const enemy={x:ex+e.vx*12,y:ey+e.vy*12};
      E.resolveTankWalls(enemy,walls(enemy.x,enemy.y));
      let best=Infinity, choice=preferred;
      const exposed=clearDrive(me,e,maze);
      for(const mov of [1,-1,0]) for(const rot of [preferred.rot,0,-1,1]) {
        const p={x:me.x,y:me.y,angle:me.angle};
        let cost=(rot!==preferred.rot?2:0)+(mov!==preferred.mov?0.4:0);
        for(let t=1;t<=30;t++) {
          move(p,t<=10?rot:0,mov);
          if(t%10)continue;
          const dx=p.x-enemy.x,dy=p.y-enemy.y,dist=Math.hypot(dx,dy);
          const bearing=Math.atan2(dy,dx), enemyAngle=Math.abs(E.angleDiff(bearing,e.angle));
          const wanted=aim===null ? bearing+Math.PI : aim;
          const myAngle=Math.abs(E.angleDiff(wanted,p.angle));
          const sight=clearDrive(p,enemy,maze);
          cost += myAngle*7;
          if (!sight) {
            cost += exposed && frame-lastPeek < 28 ? -6 : Math.min(8,dist*0.025);
            continue;
          }
          const enemyReady=Math.max(e.cooldown-t,enemyAngle/E.ROT_SPEED-t*0.45);
          const ourReady=Math.max(me.cooldown-t,myAngle/E.ROT_SPEED-t*0.2);
          const outgunned=loaded && (enemyReady < ourReady+12 || clips[me.idx]>=4);
          const safeRange=outgunned ? 153 : 58;
          cost += Math.max(0,safeRange-dist)*(outgunned?0.60:0.26);
          if (dist>safeRange) cost+=(dist-safeRange)*0.10;
          if(loaded && dist<145) {
            const parallel=Math.abs(Math.cos(bearing-p.angle));
            cost+=parallel*Math.max(0,1-enemyAngle/1.0)*9;
          }
        }
        if(cost<best){best=cost;choice={rot,mov};}
      }
      return choice;
    }

    // Four control intervals allow braking, changing steering and reaccelerating.
    // Keep distinct positions and headings so a late turn survives the pruning.
    function press(me,e,paths,waypoint,maze,clips,frame) {
      const span=[7,11,14,22], width=5;
      const sight=clearDrive(me,e,maze,5.5);
      const near=Math.hypot(me.x-e.x,me.y-e.y);
      const pursue=sight || near<36, retreat=clips[me.idx]>=4 && clips[e.idx]<4;
      const goal=pursue ? e : waypoint;
      const angles=[0,-1,1], moves=[1,-1,0];
      let beam=[{x:me.x,y:me.y,angle:me.angle,risk:0,score:0}], start=0;
      for (const length of span) {
        const candidates=[];
        for(const parent of beam) for(const rot of angles) for(const mov of moves) {
          const p={x:parent.x,y:parent.y,angle:parent.angle};
          let risk=parent.risk;
          for(let i=1;i<=length;i++) {
            const t=start+i;
            move(p,rot,mov);
            for(const path of paths) {
              if(t<path.start || t>path.end)continue;
              const age=t+path.age,dx=p.x-path.data.xs[age],dy=p.y-path.data.ys[age],d2=dx*dx+dy*dy;
              if(d2<265) risk+=(path.virtual?18:90000)/(1+t*0.05);
              else if(d2<460) risk+=(460-d2)*(path.virtual?0.002:0.025)/(1+t*0.05);
            }
          }
          const t=start+length, lead=pursue ? Math.min(14,t)*0.65 : 0;
          const dx=goal.x+lead*(pursue?e.vx:0)-p.x,dy=goal.y+lead*(pursue?e.vy:0)-p.y;
          const dist=Math.hypot(dx,dy), a=Math.atan2(dy,dx);
          const turn=Math.abs(E.angleDiff(a,p.angle));
          let score=risk+Math.abs(dist-(pursue?(retreat?110:23):0))+(pursue?22:14)*turn;
          if (pursue && frame-lastPeek<14 && clips[e.idx]<4 && near<100 && !clearDrive(p,e,maze,5.5)) score-=18;
          candidates.push({...p,risk,score,first:parent.first||{rot,mov}});
        }
        candidates.sort((a,b)=>a.score-b.score);
        beam=[];
        for(const p of candidates) {
          if(beam.some(q=>(p.x-q.x)**2+(p.y-q.y)**2<49 && Math.abs(E.angleDiff(p.angle,q.angle))<0.30))continue;
          beam.push(p); if(beam.length===width)break;
        }
        start+=length;
      }
      return beam[0].first;
    }

    let loadedCones = [];
    function mpcDodge(me, paths, preferred, maze) {
      if (!paths.length && !loadedCones.length) return preferred;
      function evaluate(rot, mov, turnTicks, nextRot = 0, nextMov = mov) {
        const p = { x: me.x, y: me.y, angle: me.angle };
        let penalty = 0;
        for (let t = 1; t <= horizon; t++) {
          move(p, t <= turnTicks ? rot : nextRot, t <= turnTicks ? mov : nextMov);
          if (t%6===0 && t<=36) for(const cone of loadedCones) {
            const dx=p.x-cone.x-cone.vx*t*0.65,dy=p.y-cone.y-cone.vy*t*0.65;
            const along=dx*cone.ax+dy*cone.ay, side=Math.abs(dx*cone.ay-dy*cone.ax);
            if(along<0 || along>109 || cone.cooldown>t) continue;
            const width=17+Math.min(21,t*0.65)+along*0.09;
            if(side<width && clearDrive(p,cone,maze,5)) penalty+=(width-side)*(112-along)*0.20/(1+t*0.055);
          }
          for (const path of paths) {
            if (t < path.start || t > path.end) continue;
            const k = path.age + t;
            const dx = path.data.xs[k] - p.x, dy = path.data.ys[k] - p.y;
            const d2 = dx * dx + dy * dy;
            if (d2 < 32 * 32) {
              const d = Math.sqrt(d2);
              penalty += (path.virtual ? 0.5 : 1) * (32 - d) ** 2 / (t + 8);
              if (d < E.TANK_RADIUS + E.BULLET_RADIUS + 0.5) penalty += (path.virtual ? 2400 : path.own ? 3e6 : 2e6) / (t + 3);
            }
          }
        }
        if (penalty > 0 && maze.adj[cellOf(p.x, p.y)].length === 1) penalty += 9;
        return penalty;
      }
      let best = preferred;
      let min = evaluate(preferred.rot, preferred.mov, 8);
      if (min < 0.01) return preferred;
      for (const mov of [1, -1, 0]) for (const rot of [0, -1, 1]) {
        if (mov === 0 && rot !== preferred.rot) continue;
        for (const turn of rot && mov ? [10, horizon] : [horizon]) {
          let cost = evaluate(rot, mov, turn);
          cost += (mov !== preferred.mov ? 1.5 : 0) + (rot !== preferred.rot ? 80 : 0);
          if (cost < min) { min = cost; best = { rot, mov }; }
        }
      }
      // Near a crossing, begin a swerve or a brake, then reverse or straighten.
      // The second control can differ in both throttle and steering.
      if (min > 18) {
        for (const mov of [1, -1, 0]) for (const rot of [0, -1, 1]) {
          const deviation = (mov !== preferred.mov ? 1.5 : 0) + (rot !== preferred.rot ? 80 : 0);
          for (const nextMov of [1, -1, 0]) for (const nextRot of [-1, 0, 1]) {
            if (!nextMov && nextRot) continue;
            const cost = deviation + 0.7 + evaluate(rot, mov, 14, nextRot, nextMov);
            if (cost < min) { min = cost; best = { rot, mov }; }
          }
        }
      }
      return best;
    }

    // Forecast three possible target positions: continue through a corridor,
    // brake, or take the next exit. The latter gives a second round a distinct
    // interception point when the first already covers the current position.
    const searchTicks = 180;
    function predictTargets(enemies, maze, me) {
      return enemies.map(e => {
        const xs = [], ys = [], exitsX = [], exitsY = [];
        const p = { x: e.x, y: e.y }, id = cellOf(e.x, e.y);
        const speed = Math.hypot(e.vx, e.vy);
        const vx = speed > 0.5 ? e.vx / speed : Math.cos(e.angle);
        const vy = speed > 0.5 ? e.vy / speed : Math.sin(e.angle);
        let escape = center(id), best = -Infinity;
        for (const n of maze.adj[id]) {
          const q = center(n), dx = q.x - e.x, dy = q.y - e.y;
          const value = (dx * vx + dy * vy) / Math.hypot(dx, dy);
          if (value > best) { best = value; escape = q; }
        }
        const ex = escape.x - e.x, ey = escape.y - e.y;
        const length = Math.max(1, Math.hypot(ex, ey));
        for (let j = 0; j <= searchTicks / 4 + 12; j++) {
          xs.push(p.x); ys.push(p.y);
          const u = Math.min(1, Math.max(0, 4*j - 10) * E.TANK_SPEED / length);
          exitsX.push(e.x + ex * u); exitsY.push(e.y + ey * u);
          p.x += e.vx * 4; p.y += e.vy * 4;
          E.resolveTankWalls(p, walls(p.x, p.y));
        }
        return { e, xs, ys, exitsX, exitsY, speed, dist:Math.hypot(e.x-me.x,e.y-me.y) };
      });
    }

    function barrel(p, angle) {
      const dx = Math.cos(angle), dy = Math.sin(angle);
      return { x: p.x + dx * (E.TANK_RADIUS + 4), y: p.y + dy * (E.TANK_RADIUS + 4),
        vx: dx * E.BULLET_SPEED, vy: dy * E.BULLET_SPEED };
    }

    // Reflect the target backwards about the finite faces nearest each
    // preceding contact. Mirroring an already-unfolded image preserves order.
    // Exact forward simulation below rejects occluded or missed endpoints.
    function reflectedTurns(me, tracks, maze) {
      const turns = new Set();
      function mark(x, y) {
        const k = Math.round(E.angleDiff(Math.atan2(y-me.y, x-me.x), me.angle) / E.ROT_SPEED);
        turns.add(k); turns.add(k-1); turns.add(k+1);
      }
      for (const track of tracks) {
        const e = track.e;
        const j = Math.min(15, Math.round(Math.hypot(e.x-me.x,e.y-me.y) / (4*E.BULLET_SPEED)));
        const x = track.xs[j], y = track.ys[j];
        mark(x,y); mark(e.x,e.y);
        let layer = [{ x, y, cx:x, cy:y, prev:null, cost:0 }];
        for (let depth = 1; depth <= 3; depth++) {
          const next = [];
          for (const image of layer) {
            for (const w of maze.wallSegs) {
              if (w === image.prev) continue;
              const cx = Math.max(w.x1, Math.min(w.x2, image.cx));
              const cy = Math.max(w.y1, Math.min(w.y2, image.cy));
              const leg = Math.hypot(cx-image.cx, cy-image.cy);
              if (leg < 2 || leg > 172) continue;
              const horizontal = w.dir === "h";
              const sign = Math.sign(horizontal ? image.cy - w.y1 : image.cx - w.x1);
              const face = (horizontal ? w.y1 : w.x1) + sign * (E.BULLET_RADIUS + 2.4);
              const rx = horizontal ? image.x : 2 * face - image.x;
              const ry = horizontal ? 2 * face - image.y : image.y;
              if (Math.hypot(rx-me.x,ry-me.y) > E.BULLET_SPEED * searchTicks + 17) continue;
              mark(rx,ry);
              next.push({x:rx,y:ry,cx,cy,prev:w,cost:image.cost+leg+0.12*Math.hypot(me.x-cx,me.y-cy)});
            }
          }
          if (depth < 3) layer = next.sort((a,b) => a.cost-b.cost).slice(0,4);
        }
      }
      return turns;
    }

    function shotScore(pose, angle, delay, tracks, ownClip, limit) {
      let p = barrel(pose, angle), bounces = 0, best = limit;
      for (let t = 1; t <= searchTicks; t++) {
        p = E.stepBulletPoint(p.x, p.y, p.vx, p.vy, walls(p.x, p.y));
        if (p.bounced && ++bounces > 3) break;
        const base = t * 0.81 + delay * 0.72 + bounces * 4;
        if (base >= best) break;
        if (t % 3 !== 1) continue;
        const j = Math.min(tracks[0].xs.length-1, Math.round((t+delay)/4));
        for (const a of tracks) {
          const e = a.e;
          const cont = (p.x-a.xs[j])**2 + (p.y-a.ys[j])**2;
          const brake = (p.x-e.x)**2 + (p.y-e.y)**2;
          const exit = (p.x-a.exitsX[j])**2 + (p.y-a.exitsY[j])**2;
          const d2 = Math.min(cont, brake, exit);
          if (d2 >= hitRadius**2) continue;
          const penalty = Math.min(cont < hitRadius**2 ? cont * 0.045 : Infinity,
            brake < hitRadius**2 ? brake * 0.05 + Math.min(17, a.speed*t*0.42) : Infinity,
            exit < hitRadius**2 ? exit * 0.045 + (ownClip ? 9 : 23) : Infinity);
          best = Math.min(best, base + penalty + Math.min(19,a.dist*0.05));
        }
      }
      return best;
    }

    function acquire(me, enemies, maze, ownClip) {
      const tracks = predictTargets(enemies, maze, me);
      const turns = reflectedTurns(me, tracks, maze);
      // Discrete collisions move the effective reflecting face by up to one
      // step. Extra lattice headings also cover turns beyond the image budget.
      for (let k=-60; k<=60; k+=3) turns.add(k);
      let angle = null, best = 121;
      for (const k of turns) {
        if (Math.abs(k) > 61 || Math.abs(k) > best) continue;
        const a = me.angle + k * E.ROT_SPEED;
        const score = shotScore(me, a, Math.abs(k), tracks, ownClip, best);
        if (score < best) { best = score; angle = a; }
      }
      return angle;
    }

    const cellOf = (x, y) => Math.max(0, Math.min(E.ROWS - 1, Math.floor(y / E.CELL))) * E.COLS +
      Math.max(0, Math.min(E.COLS - 1, Math.floor(x / E.CELL)));
    const center = id => ({ x: (id % E.COLS + 0.5) * E.CELL, y: (Math.floor(id / E.COLS) + 0.5) * E.CELL });
    let distances;
    function clearDrive(a, b, maze, pad = E.TANK_RADIUS + 2.35) {
      const dx = b.x - a.x, dy = b.y - a.y;
      for (const w of maze.wallSegs) {
        const x1 = w.x1 - pad, x2 = w.x2 + pad, y1 = w.y1 - pad, y2 = w.y2 + pad;
        if ((a.x < x1 && b.x < x1) || (a.x > x2 && b.x > x2) ||
            (a.y < y1 && b.y < y1) || (a.y > y2 && b.y > y2)) continue;
        const tx1 = dx ? (x1 - a.x) / dx : -Infinity, tx2 = dx ? (x2 - a.x) / dx : Infinity;
        const ty1 = dy ? (y1 - a.y) / dy : -Infinity, ty2 = dy ? (y2 - a.y) / dy : Infinity;
        if (Math.max(0, Math.min(tx1, tx2), Math.min(ty1, ty2)) <=
            Math.min(1, Math.max(tx1, tx2), Math.max(ty1, ty2))) return false;
      }
      return true;
    }

    let shelter = null, shelterFrame = 0;
    function safeWaypoint(me,enemies,maze,frame) {
      const here = cellOf(me.x,me.y);
      if (!shelter || frame >= shelterFrame) {
        let best = -Infinity;
        const locs=enemies.map(e=>cellOf(e.x,e.y));
        const rivalAlternatives=enemies.map((e,i)=> {
          let nearest=Infinity;
          for(let j=0;j<enemies.length;j++) if(i!==j) {
            const other=enemies[j];
            nearest=Math.min(nearest,Math.hypot(other.x-e.x,other.y-e.y)+40*distances[locs[i]][locs[j]]);
          }
          return nearest;
        });
        const previous=shelter;
        for(let id=0;id<maze.adj.length;id++) {
          const travel=distances[here][id];
          if (travel>4) continue;
          const q=center(id);
          let closest=Infinity, risk=0;
          for(let i=0;i<enemies.length;i++) {
            const e=enemies[i], d= Math.hypot(e.x-q.x,e.y-q.y);
            const steps=distances[id][locs[i]];
            const effective = d + Math.min(5,steps)*38;
            closest=Math.min(closest,effective);
            risk+=Math.max(0,310-effective)*0.8;
            risk+=Math.max(0,Math.min(440,rivalAlternatives[i])-effective+35)*1.6;
            if (d<300 && clearDrive(e,q,maze)) risk+=(300-d)*0.85;
          }
          const value = Math.min(510,closest) - risk - travel*23
            + (maze.adj[id].length>=2?9:0) + (previous && id===previous.id?30:0);
          if(value>best) { best=value;shelter={id,x:q.x,y:q.y}; }
        }
        shelterFrame=frame+18;
      }
      if(clearDrive(me,shelter,maze)) return shelter;
      const next=maze.adj[here].find(n=>distances[shelter.id][n]<distances[shelter.id][here]);
      return center(next===undefined?here:next);
    }


    function holdDistance(count, frame) {
      return count >= 3 || (count === 2 && frame < 850);
    }

    function navigate(me, enemies, maze, frame) {
      const here = cellOf(me.x, me.y);
      let target = enemies[0], best = Infinity;
      const enemyCells = enemies.map(e => cellOf(e.x, e.y));
      for (let i = 0; i < enemies.length; i++) {
        const e = enemies[i];
        const cost = distances[here][enemyCells[i]] * 80 + 0.35 * Math.hypot(me.x - e.x, me.y - e.y);
        if (cost < best) { target = e; best = cost; }
      }
      let goal = cellOf(target.x, target.y);
      let dest = target;
      if (holdDistance(enemies.length, frame)) {
        let score = -Infinity;
        for (let i = 0; i < maze.adj.length; i++) {
          let min = Infinity, crowd = 0;
          for (const eid of enemyCells) {
            const d = distances[i][eid];
            min = Math.min(min, d);
            crowd += Math.max(0, 3 - d);
          }
          const p = center(i);
          let closestPx = Infinity;
          for (const e of enemies) closestPx = Math.min(closestPx, Math.hypot(e.x - p.x, e.y - p.y));
          const s = Math.min(320, closestPx) / 22 + Math.min(5, min) * 6 - crowd * 2.6 - distances[here][i] * 2
            - (maze.adj[i].length < 2 ? 4 : 0);
          if (s > score) { goal = i; score = s; }
        }
        dest = center(goal);
      }
      if (clearDrive(me, dest, maze)) return dest;
      let id = here;
      let waypoint = center(here);
      for (let k = 0; k < 4 && id !== goal; k++) {
        const next = maze.adj[id].find(n => distances[goal][n] < distances[goal][id]);
        if (next === undefined) break;
        const candidate = center(next);
        if (!clearDrive(me, candidate, maze)) {
          if (!k) {
            const a = center(id);
            const door = { x: (a.x + candidate.x) / 2, y: (a.y + candidate.y) / 2 };
            if (clearDrive(me, door, maze)) waypoint = door;
          }
          break;
        }
        waypoint = candidate;
        id = next;
      }
      return waypoint;
    }

    function glide(me, rot, mov, aiming) {
      if (!mov) return { rot, mov };
      const p = { x:me.x, y:me.y, angle:me.angle };
      let blocked = 0;
      for (let t = 0; t < 8; t++) {
        const x = p.x, y = p.y;
        move(p, t < 4 ? rot : 0, mov);
        blocked += (mov > 0 ? E.TANK_SPEED : E.TANK_BACK_SPEED) - Math.hypot(p.x-x,p.y-y);
      }
      if (blocked < 1.8) return { rot,mov };
      if (aiming || Math.hypot(p.x-me.x,p.y-me.y) < 2) return { rot,mov:0 };
      const tangent = Math.atan2((p.y-me.y)*mov,(p.x-me.x)*mov);
      return { rot:Math.sign(E.angleDiff(tangent,me.angle)),mov };
    }

    // Keep a certified continuation against our own rounds. Each certificate
    // ends in a parking position safe until the last live round expires.
    let fallback = { rot: 0, mov: 0, left: 0 };
    function certify(next, action, tracks) {
      function clear(p, t, park) {
        for (const { data, age, enemy } of tracks) {
          const first = Math.max(enemy ? 1 : E.BULLET_ARM_FRAMES, age + t);
          const expiry = enemy ? Math.min(E.BULLET_LIFETIME,age+110) : E.BULLET_LIFETIME;
          const last = park ? expiry : Math.min(expiry, age + t);
          for (let i = first; i <= last; i++) {
            if ((p.x - data.xs[i]) ** 2 + (p.y - data.ys[i]) ** 2 < (hitRadius + 0.2) ** 2) return false;
          }
        }
        return true;
      }
      if (!clear(next, 1, false)) return false;
      if (clear(next, 1, true)) {
        fallback = { rot: 0, mov: 0, left: 0 };
        return true;
      }
      for (const mov of action.mov ? [action.mov, -action.mov] : [1, -1]) {
        for (const rot of [0, action.rot || 1, -(action.rot || 1)]) {
          const p = { ...next };
          for (let t = 2; t <= 32; t++) {
            move(p, rot, mov);
            if (!clear(p, t, false)) break;
            if ((t === 12 || t === 22 || t === 32) && clear(p, t, true)) {
              fallback = { rot, mov, left: t - 1 };
              return true;
            }
          }
        }
      }
      return false;
    }

    function protect(me, action, shoot, bullets) {
      const next = { x: me.x, y: me.y, angle: me.angle };
      move(next, action.rot, action.mov);
      const tracks = [];
      for (const b of bullets) {
        if (b.ownerIdx === me.idx) tracks.push({ data: forecast(b), age: b.age });
      }
      const incoming = [];
      for (const b of bullets) {
        if (b.ownerIdx === me.idx || Math.hypot(b.x-me.x,b.y-me.y)>330) continue;
        const tr = forecast(b);
        for(let t=b.age+1;t<=Math.min(b.age+110,E.BULLET_LIFETIME);t+=3) {
          if ((tr.xs[t]-me.x)**2+(tr.ys[t]-me.y)**2<90**2) {
            incoming.push({data:tr, age:b.age, enemy:true}); break;
          }
        }
      }
      if (shoot) {
        const dx = Math.cos(next.angle), dy = Math.sin(next.angle);
        const b = { x: next.x + dx * (E.TANK_RADIUS + 4), y: next.y + dy * (E.TANK_RADIUS + 4),
          vx: dx * E.BULLET_SPEED, vy: dy * E.BULLET_SPEED, age: 0 };
        tracks.push({ data: forecast(b), age: 0 });
        if (certify(next, action, tracks.concat(incoming))) return { ...action, shoot: true };
        tracks.pop();
      }
      if (incoming.length) {
        const all = tracks.concat(incoming);
        if (certify(next, action, all)) return {...action,shoot:false};
        for (const mov of [action.mov,1,-1,0]) for (const rot of [action.rot,0,-1,1]) {
          const p = {x:me.x,y:me.y,angle:me.angle};
          move(p,rot,mov);
          if(certify(p,{rot,mov},all)) return {rot,mov,shoot:false};
        }
      }
      if (!tracks.length || certify(next, action, tracks)) return { ...action, shoot: false };
      if (fallback.left > 0) {
        fallback.left--;
        return { rot: fallback.rot, mov: fallback.mov, shoot: false };
      }
      return { rot: action.rot, mov: 0, shoot: false };
    }

    return {
      onRoundStart(maze) {
        fallback = { rot: 0, mov: 0, left: 0 };
        indexWalls(maze);
        distances = maze.adj.map((_, i) => E.computeBFSFrom(maze, Math.floor(i / E.COLS), i % E.COLS));
        aimLockAngle = null;
        aimLockTTL = 0;
        offenseTracks = []; nextForecast = 0; duelForecast = null; lastPeek = -100; shelter=null; shelterFrame=0;
      },
      act(me, state) {
        const { maze, tanks, bullets } = state;

        // The nearest opponent sets the close-range reverse threshold.
        let target = null;
        let minDist = Infinity, bestThreat = Infinity;
        for (let i = 0; i < tanks.length; i++) {
          const e = tanks[i];
          if (!e.alive || e.idx === me.idx) continue;
          const d = Math.hypot(e.x - me.x, e.y - me.y);
          const angle = Math.abs(E.angleDiff(Math.atan2(me.y-e.y,me.x-e.x),e.angle));
          const threat = d + (clearDrive(me,e,maze,5) ? 0 : 125) + Math.min(1.7,angle)*17;
          if (threat < bestThreat) { minDist = d; target = e; bestThreat = threat; }
        }
        const paths = nearby(me, bullets);
        loadedCones=[];
        if (!target) return protect(me, mpcDodge(me, paths, { rot: 0, mov: 0 }, maze), false, bullets);

        const clips = new Uint8Array(tanks.length);
        for (const b of bullets) clips[b.ownerIdx]++;
        const ownClip = clips[me.idx];
        if (tanks.length>2) for(const e of tanks) {
          if(e.idx===me.idx || !e.alive || clips[e.idx]>=E.MAX_CLIP || (me.x-e.x)**2+(me.y-e.y)**2>170**2) continue;
          loadedCones.push({x:e.x,y:e.y,vx:e.vx,vy:e.vy,ax:Math.cos(e.angle),ay:Math.sin(e.angle),cooldown:e.cooldown});
        }
        const canFire = me.cooldown <= 0 && ownClip < E.MAX_CLIP;

        const enemies = tanks.filter(e => e.alive && e.idx !== me.idx);
        if (state.roundFrames >= nextForecast || enemies.length !== offenseTracks.length) {
          offenseTracks = predictTargets(enemies, maze, me);
          nextForecast = state.roundFrames + 4;
        } else {
          // Some hosts copy the state on each tick. Use the current tank pose in
          // either host while keeping the previously computed lane coordinates.
          for (const track of offenseTracks) track.e = tanks[track.e.idx];
        }
        const tactical = minDist < 270;
        if (tactical && (!duelForecast || duelForecast.idx !== target.idx || state.roundFrames >= duelForecast.frame + 5)) {
          duelForecast = escapeLanes(target, bullets, state.roundFrames);
        }
        if (--aimLockTTL <= 0) {
          aimLockAngle = ownClip < E.MAX_CLIP
            ? tactical ? pickVolley(me, duelForecast, state.roundFrames) : acquire(me, enemies, maze, ownClip)
            : null;
          aimLockTTL = tactical ? 6 : aimLockAngle === null ? 10 : 8;
        }
        const hiding = enemies.length>=2 && state.roundFrames<2500;
        const waypoint = hiding ? safeWaypoint(me,enemies,maze,state.roundFrames) : navigate(me,enemies,maze,state.roundFrames);
        const navAngle = Math.atan2(waypoint.y-me.y, waypoint.x-me.x);
        const navDist = Math.hypot(waypoint.x-me.x,waypoint.y-me.y);
        const bearing = Math.atan2(target.y-me.y,target.x-me.x);
        const sight = clearDrive(me, target, maze);
        const duel = minDist < 225 && (sight || minDist<95);
        let aim = aimLockAngle;
        if (duel && (sight || aim === null)) {
          const rx=target.x-me.x, ry=target.y-me.y, v2=target.vx**2+target.vy**2;
          const dot=rx*target.vx+ry*target.vy;
          const closing=E.BULLET_SPEED**2-v2;
          const flight=Math.max(0,Math.min(49,(dot+Math.sqrt(dot*dot+closing*minDist**2))/closing-5));
          const q={x:target.x+target.vx*flight,y:target.y+target.vy*flight};
          E.resolveTankWalls(q,walls(q.x,q.y));
          aim = Math.atan2(q.y-me.y,q.x-me.x);
        }
        const aiming = aim !== null && (duel || navDist<24 || !holdDistance(enemies.length,state.roundFrames));
        let diff = E.angleDiff(aiming ? aim : navAngle,me.angle), mov=1;
        if (duel) {
          const face=Math.cos(E.angleDiff(bearing,me.angle));
          const enemyTurn=Math.abs(E.angleDiff(bearing+Math.PI,target.angle));
          const advantage=(enemyTurn-Math.abs(diff))/E.ROT_SPEED;
          const approach=ownClip<5 && (Math.abs(diff)<0.8 || advantage>0 || clips[target.idx]>=4);
          mov = (approach || (minDist>165 && ownClip<4) ? 1 : -1)*Math.sign(face || 1);
        } else if (aiming) {
          const toward=Math.cos(E.angleDiff(navAngle,me.angle));
          mov = Math.abs(toward)<0.45 || navDist<8 ? 0 : Math.sign(toward);
        } else if (Math.abs(diff)>2.10) {
          diff=E.angleDiff(navAngle+Math.PI,me.angle); mov=-1;
        } else if (Math.abs(diff)>1.08 || navDist<6) mov=0;
        if(hiding && (minDist>100 || !clearDrive(me,target,maze,5))) {
          if(navDist<12 || minDist>155) { mov=0; diff=E.angleDiff(aim===null?bearing:aim,me.angle); }
          else {
            diff=E.angleDiff(navAngle,me.angle);
            mov=1;
            if(Math.abs(diff)>1.9) {diff=E.angleDiff(navAngle+Math.PI,me.angle); mov=-1;}
            if(Math.abs(diff)>1.2) mov=0;
          }
        }
        const rot = Math.abs(diff)>E.ROT_SPEED/2 ? Math.sign(diff) : 0;
        anticipate(me,enemies,paths,clips);
        let preferred=duel ? {rot,mov} : glide(me,rot,mov,aiming);
        if (tactical && minDist < 188 && ownClip>=4 && clips[target.idx]<3) preferred = combatDrive(me,target,preferred,aim,clips,maze,state.roundFrames);
        let action;
        const disengaging=(target.x-me.x)*target.vx+(target.y-me.y)*target.vy>0;
        if(enemies.length===1 && (state.roundFrames>(tanks.length===2 ? 650 : 580) || disengaging && clips[target.idx]>=3 && minDist>95)) {
          action=press(me,target,paths,waypoint,maze,clips,state.roundFrames);
        } else action=mpcDodge(me,paths,preferred,maze);
        // Grab a fleeting muzzle window even while the avoidance plan turns.
        // At these ranges a one-step steering adjustment can decide a duel.
        if (canFire && minDist<67) {
          let top = 0;
          for(const rr of [action.rot,rot,0,1,-1]) for(const mm of [action.mov,1,-1,0]) {
            const q={x:me.x,y:me.y,angle:me.angle};
            move(q,rr,mm);
            let b=barrel(q,q.angle);
            for(let t=1;t<=19;t++) {
              b=E.stepBulletPoint(b.x,b.y,b.vx,b.vy,walls(b.x,b.y));
              const dx=b.x-target.x-target.vx*t,dy=b.y-target.y-target.vy*t;
              const margin=hitRadius-Math.hypot(dx,dy);
              const value=margin-0.5*t-(rr!==rot?0.4:0);
              if(value>top){ top=value; action={rot:rr,mov:mm}; }
            }
          }
        }
        let shoot=false;
        if (canFire) {
          const urgent = duel && minDist<165;
          const tracks = urgent ? offenseTracks.filter(a=>a.e.idx===target.idx) : offenseTracks;
          const budget = [78,51,35,19,9][ownClip];
          const next={x:me.x,y:me.y,angle:me.angle};
          move(next,action.rot,action.mov);
          if (tactical) {
            const value = volleyValue(next,next.angle,0,duelForecast,state.roundFrames);
            shoot = value > [51,77,98,116,127][ownClip] ||
              (ownClip<2 && (state.roundFrames>600 || disengaging && clips[target.idx]>=3) && shotScore(next,next.angle,0,tracks,ownClip,85)<85);
          } else shoot=tracks.length>0 && shotScore(next,next.angle,0,tracks,ownClip,budget)<budget;
        }
        const result = protect(me, action, shoot, bullets);
        if (result.shoot) { lastPeek = state.roundFrames; aimLockAngle = null; aimLockTTL = 3; }
        return result;
      },
    };
  }

  return {
    id: "gpt62",
    name: "GPT-6.2 Astra",
    color: "#0f766e",
    createBot,
  };
}));

