import {
  AmbientLight,
  DirectionalLight,
  DoubleSide,
  Mesh,
  MeshLambertMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  SRGBColorSpace,
  CanvasTexture,
  WebGLRenderer,
} from 'three';

// Match the camera's focal plane to the DOM, in CSS pixels.
export function scatter(paper: HTMLElement, signal: AbortSignal, finish: () => void) {
  const canvas = document.createElement('canvas');
  canvas.className = 'paperFlight';
  canvas.setAttribute('aria-hidden', 'true');
  const context = canvas.getContext('webgl2', { alpha: true, antialias: true });
  if (!context) return finish();
  const renderer = new WebGLRenderer({ canvas, context, alpha: true, antialias: true });
  const w = innerWidth,
    h = innerHeight,
    rect = paper.getBoundingClientRect();
  const camera = new PerspectiveCamera(45, w / h, 1, h * 6);
  camera.position.z = h / (2 * Math.tan(Math.PI / 8));
  renderer.setSize(w, h);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  const scene = new Scene();
  const key = new DirectionalLight(0xfff9ee, 2.15);
  key.position.set(-2, 3, 5);
  scene.add(key, new AmbientLight(0xffffff, 1.26));
  let frame = 0,
    start = 0;
  const cover = paper.querySelector('canvas')!;
  const sheets = Array.from({ length: 10 }, (_, i) => {
    const page = document.createElement('canvas');
    page.width = 640;
    page.height = 800;
    const ink = page.getContext('2d')!;
    ink.fillStyle = '#f6f2e6';
    ink.fillRect(0, 0, 640, 800);
    ink.fillStyle = '#24201c';
    ink.font = '21px Nunito';
    ink.fillText('Wildlife   /   Camera trap study', 48, 63);
    ink.fillText(String(i + 1).padStart(2, '0'), 555, 63);
    const offset = (i * 103) % 720;
    ink.drawImage(cover, 0, offset, 1080, 535, 48, 112, 544, 270);
    ink.font = '500 62px Melodrama, Georgia';
    ink.fillText(
      [
        'Field notes',
        'Camera sites',
        'Image labels',
        'Training set',
        'Species list',
        'Test images',
        'Site overlap',
        'Validation',
        'Random split',
        'Site holdout',
      ][i],
      48,
      484
    );
    ink.fillStyle = '#bc463a';
    ink.fillRect(48, 528, 65, 3);
    ink.fillStyle = '#24201c';
    ink.font = '29px Nunito';
    ink.fillText(
      i === 9 ? 'Accuracy at new locations fell to 71%.' : 'Wildlife identification',
      48,
      607
    );
    ink.font = '18px Nunito';
    ink.fillText('Sample report', 48, 743);
    const map = new CanvasTexture(page);
    map.colorSpace = SRGBColorSpace;
    const mesh = new Mesh(
      new PlaneGeometry(rect.width, rect.height, 24, 8),
      new MeshLambertMaterial({ map, side: DoubleSide, color: 0xeeeade })
    );
    scene.add(mesh);
    return mesh;
  });
  document.body.append(canvas);
  frame = requestAnimationFrame(draw);
  canvas.addEventListener('webglcontextlost', finish, { once: true });
  renderer.debug.onShaderError = finish;
  signal.addEventListener(
    'abort',
    () => {
      cancelAnimationFrame(frame);
      canvas.remove();
      for (const sheet of sheets) {
        sheet.geometry.dispose();
        sheet.material.map?.dispose();
        sheet.material.dispose();
      }
      renderer.dispose();
    },
    { once: true }
  );
  function draw(now: number) {
    if (!start) start = now;
    const t = (now - start) / 2900;
    if (t >= 1) return finish();
    const opacity = Math.min(1, t * 9, (1 - t) * 8);
    canvas.style.opacity = String(opacity);
    paper.style.opacity = String(1 - opacity);
    sheets.forEach((sheet, i) => {
      const u = Math.max(0, Math.min(1, (t - (9 - i) * 0.015) / 0.86));
      const lift = Math.sin(Math.PI * u) ** 2;
      const theta = i * 2.4;
      const x = rect.left + rect.width / 2 - w / 2,
        y = h / 2 - rect.top - rect.height / 2;
      const gust = Math.sin(2 * Math.PI * u);
      const near = i === 9;
      sheet.position.set(
        x + lift * ((near ? -0.11 : Math.cos(theta) * 0.39) * w - x * 0.84 + gust * w * 0.12),
        y + lift * ((near ? 0.04 : Math.sin(theta) * 0.4) * h - y + gust * h * 0.18),
        (i - 9) * 0.6 + h * lift * (near ? 0.19 : -0.18 + Math.sin(theta) * 0.22)
      );
      sheet.rotation.set(
        lift * (0.32 * gust + 0.18 * Math.sin(theta)),
        lift * (near ? 0.24 : 1.03 * Math.cos(theta + u * 3)),
        lift * (near ? -0.1 : 0.7 * Math.sin(theta) + gust * 0.5)
      );
      const pos = sheet.geometry.attributes.position;
      for (let j = 0; j < pos.count; j++) {
        const a = pos.getX(j) / rect.width,
          b = pos.getY(j) / rect.height;
        pos.setZ(
          j,
          rect.width * lift * (0.08 * Math.sin(5 * a + 2 * b + u * 6 + theta) + 0.22 * a * a)
        );
      }
      pos.needsUpdate = true;
      sheet.geometry.computeVertexNormals();
    });
    renderer.render(scene, camera);
    if (!signal.aborted) frame = requestAnimationFrame(draw);
  }
}
