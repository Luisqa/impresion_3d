/**
 * Zero-dependency WebGL 3D mesh & print-bed viewer (Z-up, millimeter units).
 */
class Viewer3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl =
      canvas.getContext("webgl", { antialias: true, alpha: false }) ||
      canvas.getContext("experimental-webgl", { antialias: true, alpha: false });

    this.yaw = -Math.PI * 0.72;
    this.pitch = 0.52;
    this.distance = 160;
    this.target = [0, 0, 20];
    this.autoRotate = false;
    this.wireframe = false;

    this.meshBuffer = null;
    this.normalBuffer = null;
    this.triVertexCount = 0;

    this.gridBuffer = null;
    this.gridColorBuffer = null;
    this.gridVertexCount = 0;

    this._dragging = false;
    this._panning = false;
    this._lastX = 0;
    this._lastY = 0;
    this._raf = null;

    if (!this.gl) {
      return;
    }
    this._initShaders();
    this._buildPrintBedGrid(200, 10);
    this._bindEvents();
    this._startLoop();
  }

  _compileShader(type, src) {
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error("Shader compile error:", gl.getShaderInfoLog(sh));
    }
    return sh;
  }

  _initShaders() {
    const gl = this.gl;

    const meshVs = `
      attribute vec3 aPos;
      attribute vec3 aNorm;
      uniform mat4 uMVP;
      uniform mat4 uModel;
      varying vec3 vNorm;
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = uModel * vec4(aPos, 1.0);
        vWorldPos = wp.xyz;
        vNorm = normalize(mat3(uModel) * aNorm);
        gl_Position = uMVP * vec4(aPos, 1.0);
      }
    `;
    const meshFs = `
      precision mediump float;
      varying vec3 vNorm;
      varying vec3 vWorldPos;
      uniform vec3 uColor;
      uniform vec3 uCamPos;
      void main() {
        vec3 n = normalize(vNorm);
        if (!gl_FrontFacing) n = -n;
        vec3 l1 = normalize(vec3(0.55, -0.65, 0.85));
        vec3 l2 = normalize(vec3(-0.7, 0.6, 0.4));
        vec3 viewDir = normalize(uCamPos - vWorldPos);
        float d1 = max(dot(n, l1), 0.0);
        float d2 = max(dot(n, l2), 0.0);
        vec3 halfVec = normalize(l1 + viewDir);
        float spec = pow(max(dot(n, halfVec), 0.0), 36.0) * 0.25;
        vec3 lit = uColor * (0.28 + 0.65 * d1 + 0.26 * d2) + vec3(spec);
        gl_FragColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
      }
    `;

    this.meshProg = gl.createProgram();
    gl.attachShader(this.meshProg, this._compileShader(gl.VERTEX_SHADER, meshVs));
    gl.attachShader(this.meshProg, this._compileShader(gl.FRAGMENT_SHADER, meshFs));
    gl.linkProgram(this.meshProg);

    this.mLoc = {
      aPos: gl.getAttribLocation(this.meshProg, "aPos"),
      aNorm: gl.getAttribLocation(this.meshProg, "aNorm"),
      uMVP: gl.getUniformLocation(this.meshProg, "uMVP"),
      uModel: gl.getUniformLocation(this.meshProg, "uModel"),
      uColor: gl.getUniformLocation(this.meshProg, "uColor"),
      uCamPos: gl.getUniformLocation(this.meshProg, "uCamPos"),
    };

    const lineVs = `
      attribute vec3 aPos;
      attribute vec3 aCol;
      uniform mat4 uMVP;
      varying vec3 vCol;
      void main() {
        vCol = aCol;
        gl_Position = uMVP * vec4(aPos, 1.0);
      }
    `;
    const lineFs = `
      precision mediump float;
      varying vec3 vCol;
      void main() {
        gl_FragColor = vec4(vCol, 1.0);
      }
    `;

    this.lineProg = gl.createProgram();
    gl.attachShader(this.lineProg, this._compileShader(gl.VERTEX_SHADER, lineVs));
    gl.attachShader(this.lineProg, this._compileShader(gl.FRAGMENT_SHADER, lineFs));
    gl.linkProgram(this.lineProg);

    this.lLoc = {
      aPos: gl.getAttribLocation(this.lineProg, "aPos"),
      aCol: gl.getAttribLocation(this.lineProg, "aCol"),
      uMVP: gl.getUniformLocation(this.lineProg, "uMVP"),
    };
  }

  _buildPrintBedGrid(halfSizeMm, stepMm) {
    const gl = this.gl;
    const pos = [];
    const col = [];
    const pushLine = (x1, y1, z1, x2, y2, z2, r, g, b) => {
      pos.push(x1, y1, z1, x2, y2, z2);
      col.push(r, g, b, r, g, b);
    };

    for (let v = -halfSizeMm; v <= halfSizeMm; v += stepMm) {
      if (v === 0) continue;
      const major = v % 50 === 0;
      const c = major ? [0.27, 0.34, 0.44] : [0.16, 0.2, 0.27];
      pushLine(v, -halfSizeMm, 0, v, halfSizeMm, 0, c[0], c[1], c[2]);
      pushLine(-halfSizeMm, v, 0, halfSizeMm, v, 0, c[0], c[1], c[2]);
    }

    // X axis (red) & Y axis (green) & Z axis stub (blue)
    pushLine(-halfSizeMm, 0, 0.05, halfSizeMm, 0, 0.05, 0.85, 0.25, 0.25);
    pushLine(0, -halfSizeMm, 0.05, 0, halfSizeMm, 0.05, 0.22, 0.78, 0.38);
    pushLine(0, 0, 0, 0, 0, 35, 0.28, 0.56, 0.96);

    this.gridBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos), gl.STATIC_DRAW);

    this.gridColorBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridColorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(col), gl.STATIC_DRAW);

    this.gridVertexCount = pos.length / 3;
  }

  setMesh(positionsFloat32, normalsFloat32, boundsMm) {
    if (!this.gl) return;
    const gl = this.gl;

    if (this.meshBuffer) gl.deleteBuffer(this.meshBuffer);
    if (this.normalBuffer) gl.deleteBuffer(this.normalBuffer);

    this.meshBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, positionsFloat32, gl.STATIC_DRAW);

    this.normalBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.normalBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, normalsFloat32, gl.STATIC_DRAW);

    this.triVertexCount = positionsFloat32.length / 3;

    if (boundsMm) {
      const minB = boundsMm[0];
      const maxB = boundsMm[1];
      const cx = 0.5 * (minB[0] + maxB[0]);
      const cy = 0.5 * (minB[1] + maxB[1]);
      const cz = 0.5 * (minB[2] + maxB[2]);
      const diag = Math.hypot(maxB[0] - minB[0], maxB[1] - minB[1], maxB[2] - minB[2]);
      this.target = [cx, cy, cz];
      this.distance = Math.max(45, diag * 1.85);
      this.boundsDiag = diag;
    }
  }

  resetView() {
    this.yaw = -Math.PI * 0.72;
    this.pitch = 0.52;
    if (this.boundsDiag) {
      this.distance = Math.max(45, this.boundsDiag * 1.85);
    } else {
      this.distance = 160;
    }
  }

  _bindEvents() {
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("mousedown", (e) => {
      this._dragging = true;
      this._panning = e.button === 2 || e.shiftKey;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
    });
    window.addEventListener("mouseup", () => {
      this._dragging = false;
    });
    window.addEventListener("mousemove", (e) => {
      if (!this._dragging) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;

      if (this._panning) {
        const panScale = this.distance * 0.0014;
        const rightX = -Math.sin(this.yaw);
        const rightY = Math.cos(this.yaw);
        this.target[0] -= rightX * dx * panScale;
        this.target[1] -= rightY * dx * panScale;
        this.target[2] += dy * panScale;
      } else {
        this.yaw -= dx * 0.008;
        this.pitch = Math.max(-1.45, Math.min(1.48, this.pitch + dy * 0.008));
      }
    });
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 1.1 : 0.91;
        this.distance = Math.max(15, Math.min(900, this.distance * factor));
      },
      { passive: false }
    );
  }

  _perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  _lookAt(eye, center, up) {
    let zx = eye[0] - center[0];
    let zy = eye[1] - center[1];
    let zz = eye[2] - center[2];
    const zLen = Math.hypot(zx, zy, zz) || 1;
    zx /= zLen; zy /= zLen; zz /= zLen;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    const xLen = Math.hypot(xx, xy, xz) || 1;
    xx /= xLen; xy /= xLen; xz /= xLen;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1,
    ]);
  }

  _mulMat4(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }

  _resizeIfNeeded() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(100, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(100, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  _render() {
    const gl = this.gl;
    if (!gl) return;
    this._resizeIfNeeded();

    if (this.autoRotate && !this._dragging) {
      this.yaw += 0.008;
    }

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.06, 0.08, 0.12, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const eye = [
      this.target[0] + this.distance * Math.cos(this.pitch) * Math.cos(this.yaw),
      this.target[1] + this.distance * Math.cos(this.pitch) * Math.sin(this.yaw),
      this.target[2] + this.distance * Math.sin(this.pitch),
    ];

    const proj = this._perspective(
      (42 * Math.PI) / 180,
      this.canvas.width / Math.max(1, this.canvas.height),
      1.0,
      2500.0
    );
    const view = this._lookAt(eye, this.target, [0, 0, 1]);
    const mvp = this._mulMat4(proj, view);
    const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

    // Draw print bed grid
    gl.useProgram(this.lineProg);
    gl.uniformMatrix4fv(this.lLoc.uMVP, false, mvp);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridBuffer);
    gl.enableVertexAttribArray(this.lLoc.aPos);
    gl.vertexAttribPointer(this.lLoc.aPos, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridColorBuffer);
    gl.enableVertexAttribArray(this.lLoc.aCol);
    gl.vertexAttribPointer(this.lLoc.aCol, 3, gl.FLOAT, false, 0, 0);

    gl.drawArrays(gl.LINES, 0, this.gridVertexCount);

    // Draw reconstructed mesh
    if (this.meshBuffer && this.triVertexCount > 0) {
      gl.useProgram(this.meshProg);
      gl.uniformMatrix4fv(this.mLoc.uMVP, false, mvp);
      gl.uniformMatrix4fv(this.mLoc.uModel, false, identity);
      gl.uniform3f(this.mLoc.uCamPos, eye[0], eye[1], eye[2]);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.meshBuffer);
      gl.enableVertexAttribArray(this.mLoc.aPos);
      gl.vertexAttribPointer(this.mLoc.aPos, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.normalBuffer);
      gl.enableVertexAttribArray(this.mLoc.aNorm);
      gl.vertexAttribPointer(this.mLoc.aNorm, 3, gl.FLOAT, false, 0, 0);

      if (this.wireframe) {
        gl.uniform3f(this.mLoc.uColor, 0.25, 0.88, 0.98);
        gl.drawArrays(gl.LINES, 0, this.triVertexCount);
      } else {
        gl.uniform3f(this.mLoc.uColor, 0.94, 0.54, 0.24);
        gl.drawArrays(gl.TRIANGLES, 0, this.triVertexCount);
      }
    }
  }

  _startLoop() {
    const tick = () => {
      this._render();
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }
}

window.Viewer3D = Viewer3D;
