import { useEffect, useRef } from 'react';
import useThemeStore from '../store/useThemeStore';

export default function AnimatedBackground() {
  const canvasRef = useRef(null);
  const theme = useThemeStore((s) => s.theme);
  const mouse = useRef({ x: -1000, y: -1000 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    let animId;
    let particles = [];
    let orbs = [];
    let meteors = [];
    let ripples = [];
    let time = 0;

    const PARTICLE_COUNT = 120;
    const ORB_COUNT = 6;
    const CONNECTION_DIST = 160;
    const MOUSE_RADIUS = 250;

    const colors = {
      dark: {
        particles: ['#3b82f6', '#8b5cf6', '#06b6d4', '#ec4899', '#10b981', '#f59e0b'],
        orbs: [
          { r: 59, g: 130, b: 246 },
          { r: 139, g: 92, b: 246 },
          { r: 6, g: 182, b: 212 },
          { r: 236, g: 72, b: 153 },
          { r: 16, g: 185, b: 129 },
          { r: 245, g: 158, b: 11 },
        ],
        line: [100, 160, 255],
        mouseLine: [139, 92, 246],
        bg: [5, 5, 7],
      },
      light: {
        particles: ['#3b82f6', '#7c3aed', '#0891b2', '#db2777', '#059669', '#d97706'],
        orbs: [
          { r: 59, g: 130, b: 246 },
          { r: 124, g: 58, b: 237 },
          { r: 8, g: 145, b: 178 },
          { r: 219, g: 39, b: 119 },
          { r: 5, g: 150, b: 105 },
          { r: 217, g: 119, b: 6 },
        ],
        line: [59, 130, 246],
        mouseLine: [124, 58, 237],
        bg: [240, 242, 245],
      },
    };

    function resize() {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    }

    function createParticles() {
      const palette = theme === 'dark' ? colors.dark : colors.light;
      particles = [];
      for (let i = 0; i < PARTICLE_COUNT; i++) {
        particles.push({
          x: Math.random() * canvas.width,
          y: Math.random() * canvas.height,
          vx: (Math.random() - 0.5) * 0.5,
          vy: (Math.random() - 0.5) * 0.5,
          size: Math.random() * 2.5 + 0.5,
          color: palette.particles[Math.floor(Math.random() * palette.particles.length)],
          baseAlpha: Math.random() * 0.6 + 0.2,
          pulse: Math.random() * Math.PI * 2,
          pulseSpeed: Math.random() * 0.03 + 0.008,
          twinkle: Math.random() > 0.7,
        });
      }

      // Floating orbs — large, slow, glowing
      orbs = [];
      for (let i = 0; i < ORB_COUNT; i++) {
        const c = palette.orbs[i % palette.orbs.length];
        orbs.push({
          x: Math.random() * canvas.width,
          y: Math.random() * canvas.height,
          vx: (Math.random() - 0.5) * 0.15,
          vy: (Math.random() - 0.5) * 0.15,
          radius: Math.random() * 80 + 60,
          r: c.r, g: c.g, b: c.b,
          baseAlpha: theme === 'dark' ? (Math.random() * 0.06 + 0.03) : (Math.random() * 0.08 + 0.04),
          pulse: Math.random() * Math.PI * 2,
          pulseSpeed: Math.random() * 0.008 + 0.003,
        });
      }

      meteors = [];
    }

    function spawnMeteor() {
      const palette = theme === 'dark' ? colors.dark : colors.light;
      const c = palette.orbs[Math.floor(Math.random() * palette.orbs.length)];
      const fromLeft = Math.random() > 0.5;
      meteors.push({
        x: fromLeft ? -50 : canvas.width + 50,
        y: Math.random() * canvas.height * 0.5,
        vx: fromLeft ? (Math.random() * 3 + 2) : -(Math.random() * 3 + 2),
        vy: Math.random() * 1.5 + 0.5,
        length: Math.random() * 80 + 40,
        life: 1,
        decay: Math.random() * 0.005 + 0.003,
        r: c.r, g: c.g, b: c.b,
        width: Math.random() * 1.5 + 0.5,
      });
    }

    function onMouseMove(e) {
      const prev = { ...mouse.current };
      mouse.current.x = e.clientX;
      mouse.current.y = e.clientY;
      // Spawn ripple on significant movement
      if (Math.abs(prev.x - e.clientX) + Math.abs(prev.y - e.clientY) > 40) {
        ripples.push({ x: e.clientX, y: e.clientY, radius: 0, maxRadius: 120, alpha: 0.3 });
      }
    }

    function onMouseLeave() {
      mouse.current.x = -1000;
      mouse.current.y = -1000;
    }

    function draw() {
      time++;
      const palette = theme === 'dark' ? colors.dark : colors.light;
      const isDark = theme === 'dark';

      // Clear with slight trail effect for motion blur
      const [bgR, bgG, bgB] = palette.bg;
      ctx.fillStyle = `rgba(${bgR}, ${bgG}, ${bgB}, 0.12)`;
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Every ~3 seconds on average, full clear to prevent buildup
      if (time % 180 === 0) {
        ctx.fillStyle = `rgba(${bgR}, ${bgG}, ${bgB}, 1)`;
        ctx.fillRect(0, 0, canvas.width, canvas.height);
      }

      // === Draw floating orbs (large ambient glow) ===
      for (const orb of orbs) {
        orb.x += orb.vx;
        orb.y += orb.vy;
        orb.pulse += orb.pulseSpeed;

        // Bounce off edges softly
        if (orb.x < -orb.radius) orb.vx = Math.abs(orb.vx);
        if (orb.x > canvas.width + orb.radius) orb.vx = -Math.abs(orb.vx);
        if (orb.y < -orb.radius) orb.vy = Math.abs(orb.vy);
        if (orb.y > canvas.height + orb.radius) orb.vy = -Math.abs(orb.vy);

        const alpha = orb.baseAlpha + Math.sin(orb.pulse) * orb.baseAlpha * 0.5;
        const grad = ctx.createRadialGradient(orb.x, orb.y, 0, orb.x, orb.y, orb.radius);
        grad.addColorStop(0, `rgba(${orb.r}, ${orb.g}, ${orb.b}, ${alpha})`);
        grad.addColorStop(0.5, `rgba(${orb.r}, ${orb.g}, ${orb.b}, ${alpha * 0.3})`);
        grad.addColorStop(1, `rgba(${orb.r}, ${orb.g}, ${orb.b}, 0)`);
        ctx.globalAlpha = 1;
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(orb.x, orb.y, orb.radius, 0, Math.PI * 2);
        ctx.fill();
      }

      // === Meteors / shooting stars ===
      if (Math.random() < 0.008) spawnMeteor();

      for (let i = meteors.length - 1; i >= 0; i--) {
        const m = meteors[i];
        m.x += m.vx;
        m.y += m.vy;
        m.life -= m.decay;

        if (m.life <= 0) { meteors.splice(i, 1); continue; }

        const tailX = m.x - m.vx * (m.length / Math.sqrt(m.vx * m.vx + m.vy * m.vy));
        const tailY = m.y - m.vy * (m.length / Math.sqrt(m.vx * m.vx + m.vy * m.vy));

        const grad = ctx.createLinearGradient(m.x, m.y, tailX, tailY);
        grad.addColorStop(0, `rgba(${m.r}, ${m.g}, ${m.b}, ${m.life * 0.8})`);
        grad.addColorStop(1, `rgba(${m.r}, ${m.g}, ${m.b}, 0)`);

        ctx.beginPath();
        ctx.moveTo(m.x, m.y);
        ctx.lineTo(tailX, tailY);
        ctx.strokeStyle = grad;
        ctx.lineWidth = m.width;
        ctx.globalAlpha = m.life;
        ctx.stroke();

        // Head glow
        ctx.beginPath();
        ctx.arc(m.x, m.y, m.width * 2, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${m.r}, ${m.g}, ${m.b}, ${m.life * 0.5})`;
        ctx.fill();
      }

      // === Ripples ===
      for (let i = ripples.length - 1; i >= 0; i--) {
        const rp = ripples[i];
        rp.radius += 2;
        rp.alpha -= 0.005;
        if (rp.alpha <= 0 || rp.radius >= rp.maxRadius) { ripples.splice(i, 1); continue; }

        ctx.beginPath();
        ctx.arc(rp.x, rp.y, rp.radius, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(${palette.line[0]}, ${palette.line[1]}, ${palette.line[2]}, ${rp.alpha})`;
        ctx.lineWidth = 1;
        ctx.globalAlpha = 1;
        ctx.stroke();
      }

      // === Particles ===
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];

        // Mouse attraction (gentle pull instead of repulsion for some variety)
        const dx = p.x - mouse.current.x;
        const dy = p.y - mouse.current.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < MOUSE_RADIUS && dist > 0) {
          const force = (MOUSE_RADIUS - dist) / MOUSE_RADIUS * 0.02;
          // Inner ring repels, outer ring attracts
          if (dist < MOUSE_RADIUS * 0.4) {
            p.vx += (dx / dist) * force * 1.5;
            p.vy += (dy / dist) * force * 1.5;
          } else {
            p.vx -= (dx / dist) * force * 0.5;
            p.vy -= (dy / dist) * force * 0.5;
          }
        }

        // Gentle sine-wave drift
        p.vx += Math.sin(time * 0.001 + p.pulse) * 0.002;
        p.vy += Math.cos(time * 0.001 + p.pulse * 1.3) * 0.002;

        // Speed limit
        const speed = Math.sqrt(p.vx * p.vx + p.vy * p.vy);
        if (speed > 1.5) {
          p.vx = (p.vx / speed) * 1.5;
          p.vy = (p.vy / speed) * 1.5;
        }

        // Friction
        p.vx *= 0.998;
        p.vy *= 0.998;

        p.x += p.vx;
        p.y += p.vy;

        // Wrap around
        if (p.x < -50) p.x = canvas.width + 50;
        if (p.x > canvas.width + 50) p.x = -50;
        if (p.y < -50) p.y = canvas.height + 50;
        if (p.y > canvas.height + 50) p.y = -50;

        // Pulse + twinkle
        p.pulse += p.pulseSpeed;
        let alpha = p.baseAlpha + Math.sin(p.pulse) * 0.2;
        if (p.twinkle) {
          alpha *= 0.5 + 0.5 * Math.abs(Math.sin(time * 0.05 + p.pulse * 3));
        }
        alpha = Math.max(0.05, alpha);

        // Draw particle
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
        ctx.fillStyle = p.color;
        ctx.globalAlpha = alpha;
        ctx.fill();

        // Glow halo
        const glowSize = p.size * (p.twinkle ? 5 : 3.5);
        ctx.beginPath();
        ctx.arc(p.x, p.y, glowSize, 0, Math.PI * 2);
        const glow = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, glowSize);
        glow.addColorStop(0, p.color);
        glow.addColorStop(1, 'transparent');
        ctx.fillStyle = glow;
        ctx.globalAlpha = alpha * 0.25;
        ctx.fill();
      }

      // === Connection lines ===
      ctx.globalAlpha = 1;
      const [lr, lg, lb] = palette.line;
      for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
          const dx = particles[i].x - particles[j].x;
          const dy = particles[i].y - particles[j].y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < CONNECTION_DIST) {
            const opacity = (1 - dist / CONNECTION_DIST) * (isDark ? 0.18 : 0.12);
            ctx.beginPath();
            ctx.moveTo(particles[i].x, particles[i].y);
            ctx.lineTo(particles[j].x, particles[j].y);
            ctx.strokeStyle = `rgba(${lr}, ${lg}, ${lb}, ${opacity})`;
            ctx.lineWidth = 0.6;
            ctx.stroke();
          }
        }
      }

      // === Mouse interaction visuals ===
      const mx = mouse.current.x;
      const my = mouse.current.y;
      if (mx > 0 && my > 0) {
        const [mr, mg, mb] = palette.mouseLine;

        // Mouse glow
        const mouseGlow = ctx.createRadialGradient(mx, my, 0, mx, my, MOUSE_RADIUS * 0.6);
        mouseGlow.addColorStop(0, `rgba(${mr}, ${mg}, ${mb}, ${isDark ? 0.06 : 0.04})`);
        mouseGlow.addColorStop(1, 'transparent');
        ctx.globalAlpha = 1;
        ctx.fillStyle = mouseGlow;
        ctx.beginPath();
        ctx.arc(mx, my, MOUSE_RADIUS * 0.6, 0, Math.PI * 2);
        ctx.fill();

        // Connection lines to cursor
        for (let i = 0; i < particles.length; i++) {
          const dx = particles[i].x - mx;
          const dy = particles[i].y - my;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < MOUSE_RADIUS) {
            const opacity = (1 - dist / MOUSE_RADIUS) * 0.3;
            ctx.beginPath();
            ctx.moveTo(mx, my);
            ctx.lineTo(particles[i].x, particles[i].y);
            ctx.strokeStyle = `rgba(${mr}, ${mg}, ${mb}, ${opacity})`;
            ctx.lineWidth = 0.8;
            ctx.stroke();
          }
        }

        // Rotating ring around mouse
        const ringRadius = 30 + Math.sin(time * 0.02) * 5;
        ctx.beginPath();
        ctx.arc(mx, my, ringRadius, time * 0.02, time * 0.02 + Math.PI * 1.5);
        ctx.strokeStyle = `rgba(${mr}, ${mg}, ${mb}, 0.2)`;
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      animId = requestAnimationFrame(draw);
    }

    resize();
    createParticles();

    // Initial full clear
    const [bgR, bgG, bgB] = (theme === 'dark' ? colors.dark : colors.light).bg;
    ctx.fillStyle = `rgb(${bgR}, ${bgG}, ${bgB})`;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    draw();

    const onResize = () => { resize(); createParticles(); };
    window.addEventListener('resize', onResize);
    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseleave', onMouseLeave);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseleave', onMouseLeave);
    };
  }, [theme]);

  return (
    <canvas
      ref={canvasRef}
      className="fixed inset-0 z-0 pointer-events-none"
    />
  );
}
