// Installed by fault_worker.js before the shipped worker module evaluates.
const fault = new URLSearchParams(self.location.search).get("fault");
const proto = self.WebGL2RenderingContext?.prototype;
self.__rgFault = { fault, armed: false, injected: 0 };

if (proto && fault === "link-after-ready") {
  const post = self.postMessage.bind(self);
  self.postMessage = (message, transfer) => {
    if (message?.type === "ready") self.__rgFault.armed = true;
    return post(message, transfer);
  };
  const getProgramParameter = proto.getProgramParameter;
  proto.getProgramParameter = function (program, pname) {
    if (self.__rgFault.armed && pname === this.LINK_STATUS) {
      self.__rgFault.injected++;
      return false;
    }
    return getProgramParameter.call(this, program, pname);
  };
  const getProgramInfoLog = proto.getProgramInfoLog;
  proto.getProgramInfoLog = function (program) {
    return self.__rgFault.armed ? "rg-fault: injected post-probe link failure" : getProgramInfoLog.call(this, program);
  };
} else if (proto && fault === "gpu-expr-probe") {
  // The raw-input probe is the only shader declaring `uniform Probe` (js/host/gl/programs.js).
  const shaderSource = proto.shaderSource;
  proto.shaderSource = function (shader, source) {
    if (/uniform\s+Probe\s*\{/.test(source)) {
      self.__rgFault.injected++;
      source += "\n#error rg-fault: injected GPU expression probe failure\n";
    }
    return shaderSource.call(this, shader, source);
  };
} else if (fault) {
  throw Error("Unknown fault " + fault);
}
