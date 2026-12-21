import {
  BufferGeometry,
  BufferAttribute,
  ShaderMaterial,
  LineSegments,
  Scene,
  OrthographicCamera,
  WebGLRenderer,
} from 'three';

export function mountSphere(canvas: HTMLCanvasElement) {
  const gl = canvas.getContext('webgl2', { alpha: true, antialias: true });
  if (!gl) return;
  const renderer = new WebGLRenderer({ canvas, context: gl, alpha: true, antialias: true });
  let failed = false;
  function fallback() {
    failed = true;
    canvas.removeAttribute('data-ready');
    cancelAnimationFrame(frame);
  }
  renderer.debug.onShaderError = fallback;
  canvas.addEventListener('webglcontextlost', fallback);
  const scene = new Scene();
  const camera = new OrthographicCamera(-1, 1, 1, -1, 0.01, 10);
  camera.position.z = 3;
  const time = { value: 0 };
  const unfurl = { value: 0 };
  const cursor = { value: 0 };
  const geometry = new BufferGeometry();
  // The ribbons span the dome from left to right. Short, independent trails skim its surface.
  const strands = 640,
    segments = 224,
    trails = 15700;
  const vertices = strands * (segments + 1);
  const positions = new Float32Array((vertices + trails * 2) * 3);
  const indices = new Uint32Array((strands * segments + trails) * 2);
  for (let i = 0; i < strands; i++) {
    const seed = Math.sin(i * 78.233) * 43758.5453;
    for (let j = 0; j <= segments; j++) {
      const k = i * (segments + 1) + j;
      positions[3 * k] = (j / segments - 0.5) * Math.PI;
      positions[3 * k + 1] = (2 * i) / (strands - 1) - 1;
      positions[3 * k + 2] = seed - Math.floor(seed);
      if (j < segments) {
        const idx = (i * segments + j) * 2;
        indices[idx] = k;
        indices[idx + 1] = k + 1;
      }
    }
  }
  for (let i = 0; i < trails; i++) {
    const x = (((i * 0.754877666) % 1) - 0.5) * Math.PI;
    const phase = (i * 0.569840296) % 1;
    for (let end = 0; end < 2; end++) {
      const k = vertices + i * 2 + end;
      positions[3 * k] = x;
      positions[3 * k + 1] = phase;
      positions[3 * k + 2] = -1 - end;
      indices[strands * segments * 2 + 2 * i + end] = k;
    }
  }
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setIndex(new BufferAttribute(indices, 1));
  const material = new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    depthTest: false,
    uniforms: { time, cursor, unfurl },
    vertexShader: `
    uniform float time,cursor,unfurl;
    varying vec4 pigment;
    void main() {
      float t=time*.48;
      float a=position.x, v=position.y, seed=position.z;
      float depth, radius, opacity;
      vec3 gold=vec3(1.,.753,.352);
      if(seed<0.){
        // Both ends of a streak share a phase, so the reset never spans the hemisphere.
        float head=-seed-1.;
        float h=fract(sin(a*68.9+v*37.1)*1673.1);
        float p=fract(v+t*(.10+.08*h));
        depth=p*1.68-.09+head*(.007+.024*h);
        a+=.074*sin(3.*depth+a*4.-t*.45)+cursor*.04+.021*h;
        radius=.989+.019*h;
        opacity=(.008+.31*head)*(.2+.8*h*h)*smoothstep(0.,.03,p);
        gold=vec3(1.,.849,.61);
      }else{
        // Warp a strip in longitude and depth, leaving clear space above the crest.
        float u=a-.48*t+.09*cursor+.52;
        float f=4.25*u+.65*sin(2.3*a+t)+.73*v;
        float fold=sin(f+.9*sin(1.8*f+t*1.45));
        float twist=sin(5.2*a-1.5*t+1.1*v);
        depth=.91+.26*sin(3.*u+.76*v)+.19*fold+.18*v+.052*sin(10.*a+3.*v+t);
        a+=.22*cos(f)+.115*twist+.15*v*sin(f*.7+t);
        // Twist the strip at a travelling eddy to roll its edge under itself.
        vec2 q=vec2(a-.43*cos(t*.8),depth-.76);
        float curl=2.8*exp(-dot(q,q)*9.);
        vec2 d=mat2(cos(curl),sin(curl),-sin(curl),cos(curl))*q-q;
        a+=d.x;
        depth+=d.y;
        radius=.965+.042*sin(f+2.*v+.7*t)+.032*(seed-.5);
        if(seed<.16) radius+=.056*sin(seed*1600.);
        float glint=.5+.5*cos(5.5*a-t*1.3+v*2.);
        opacity=(.026+.34*glint*glint)*(.4+seed)*(1.-smoothstep(.28,1.,abs(v)));
      }
      vec3 point=radius*vec3(sin(a),cos(a)*cos(depth),cos(a)*sin(depth));
      gl_Position=projectionMatrix*modelViewMatrix*vec4(point,1.);
      float printed=smoothstep(.23,1.,unfurl);
      gl_Position.xy*=1.+.28*sin(unfurl*3.14159);
      if(seed<0.) opacity*=1.-smoothstep(.1,.63,unfurl);
      else {
        float line=floor((v+1.)*9.);
        float width=.36+.19*fract(line*.73);
        vec2 row=vec2(-.52+width*(1.+position.x/1.571),-.06-line*.035);
        gl_Position.xy=mix(gl_Position.xy,row,printed);
        opacity=mix(opacity,.025,printed);
      }
      pigment=vec4(mix(gold,vec3(.141,.125,.11),smoothstep(.53,.88,unfurl)),opacity);
    }`,
    fragmentShader: `varying vec4 pigment;void main(){gl_FragColor=pigment;}`,
  });
  const lines = new LineSegments(geometry, material);
  lines.frustumCulled = false;
  scene.add(lines);
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let frame = 0,
    last = 0,
    target = 0,
    visible = false;
  function draw(now: number) {
    frame = 0;
    if (failed || !visible || document.hidden) return;
    if (!motion.matches) {
      time.value += Math.min(0.06, (now - last) / 1000);
      cursor.value += (target - cursor.value) * 0.05;
      frame = requestAnimationFrame(draw);
    }
    unfurl.value = motion.matches ? 0 : Math.min(1, Math.max(0, scrollY / (0.7 * innerHeight)));
    last = now;
    renderer.render(scene, camera);
    if (!failed && !canvas.hasAttribute('data-ready')) canvas.setAttribute('data-ready', '');
  }
  function refresh() {
    cancelAnimationFrame(frame);
    last = performance.now();
    draw(last);
  }
  function resize() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setPixelRatio(Math.min(1.5, devicePixelRatio));
    renderer.setSize(w, h, false);
    const width = Math.min(2.06, (1.56 * w) / h);
    camera.left = -width / 2;
    camera.right = width / 2;
    camera.top = 1 + (0.455 * width * h) / w;
    camera.bottom = camera.top - (width * h) / w;
    camera.updateProjectionMatrix();
    refresh();
  }
  const size = new ResizeObserver(resize);
  size.observe(canvas);
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    refresh();
  });
  observer.observe(canvas.parentElement!);
  const move = (e: PointerEvent) => {
    target = e.clientX / innerWidth - 0.5;
  };
  window.addEventListener('pointermove', move);
  document.addEventListener('visibilitychange', refresh);
  motion.addEventListener('change', refresh);
  resize();
  return () => {
    canvas.removeAttribute('data-ready');
    canvas.removeEventListener('webglcontextlost', fallback);
    size.disconnect();
    observer.disconnect();
    cancelAnimationFrame(frame);
    motion.removeEventListener('change', refresh);
    document.removeEventListener('visibilitychange', refresh);
    window.removeEventListener('pointermove', move);
    material.dispose();
    geometry.dispose();
    renderer.dispose();
  };
}
