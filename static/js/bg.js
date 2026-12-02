/* Animated Interactive Cyber-Network Particle & Packet-Pulse Background */

(() => {
  const canvas = document.getElementById("bg-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  let width = 0;
  let height = 0;
  let nodes = [];
  let pulses = [];
  const mouse = { x: -9999, y: -9999, active: false };
  window.BG_STATE = { boost: false };

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    initNodes();
  }

  function initNodes() {
    const count = Math.min(72, Math.max(28, Math.floor((width * height) / 22000)));
    nodes = Array.from({ length: count }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 0.45,
      vy: (Math.random() - 0.5) * 0.45,
      r: 1.5 + Math.random() * 1.8,
      hue: Math.random() > 0.3 ? "#06b6d4" : "#8b5cf6",
    }));
  }

  window.addEventListener("mousemove", (e) => {
    mouse.x = e.clientX;
    mouse.y = e.clientY;
    mouse.active = true;
  });
  window.addEventListener("mouseleave", () => {
    mouse.active = false;
  });
  window.addEventListener("click", (e) => {
    // Emit packet ripple on click
    for (let i = 0; i < 4; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 1.6 + Math.random() * 2.2;
      pulses.push({
        x: e.clientX,
        y: e.clientY,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        life: 1.0,
        color: Math.random() > 0.5 ? "#06b6d4" : "#10b981",
      });
    }
  });
  window.addEventListener("resize", resize);

  function tick() {
    ctx.clearRect(0, 0, width, height);

    // Subtle radial ambient glow
    const grad = ctx.createRadialGradient(width * 0.25, height * 0.15, 20, width * 0.5, height * 0.5, Math.max(width, height) * 0.8);
    grad.addColorStop(0, "rgba(6, 182, 212, 0.08)");
    grad.addColorStop(0.5, "rgba(139, 92, 246, 0.04)");
    grad.addColorStop(1, "rgba(4, 7, 13, 0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);

    const speedMul = window.BG_STATE.boost ? 2.1 : 1.0;
    const linkDist = 155;

    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      n.x += n.vx * speedMul;
      n.y += n.vy * speedMul;
      if (n.x < 0 || n.x > width) n.vx *= -1;
      if (n.y < 0 || n.y > height) n.vy *= -1;

      // Gentle cursor attraction/repel interaction
      if (mouse.active) {
        const dx = mouse.x - n.x;
        const dy = mouse.y - n.y;
        const d = Math.hypot(dx, dy);
        if (d < 180 && d > 1) {
          n.x += (dx / d) * 0.35;
          n.y += (dy / d) * 0.35;
        }
      }

      // Connections
      for (let j = i + 1; j < nodes.length; j++) {
        const m = nodes[j];
        const dx = n.x - m.x;
        const dy = n.y - m.y;
        const d = Math.hypot(dx, dy);
        if (d < linkDist) {
          const alpha = (1 - d / linkDist) * (window.BG_STATE.boost ? 0.32 : 0.18);
          ctx.strokeStyle = `rgba(56, 189, 248, ${alpha.toFixed(3)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(n.x, n.y);
          ctx.lineTo(m.x, m.y);
          ctx.stroke();

          if (Math.random() < (window.BG_STATE.boost ? 0.004 : 0.0009)) {
            pulses.push({
              x: n.x,
              y: n.y,
              vx: (m.x - n.x) / 35,
              vy: (m.y - n.y) / 35,
              life: 1.0,
              color: "#10b981",
            });
          }
        }
      }

      // Mouse link
      if (mouse.active) {
        const dm = Math.hypot(mouse.x - n.x, mouse.y - n.y);
        if (dm < 170) {
          ctx.strokeStyle = `rgba(16, 185, 129, ${((1 - dm / 170) * 0.35).toFixed(3)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(n.x, n.y);
          ctx.lineTo(mouse.x, mouse.y);
          ctx.stroke();
        }
      }

      ctx.fillStyle = n.hue;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Packet pulses
    pulses = pulses.filter((p) => p.life > 0.02);
    for (const p of pulses) {
      p.x += p.vx;
      p.y += p.vy;
      p.life *= 0.95;
      ctx.fillStyle = p.color;
      ctx.globalAlpha = p.life;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 2.3, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
    }

    requestAnimationFrame(tick);
  }

  resize();
  requestAnimationFrame(tick);
})();
