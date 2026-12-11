import http from "k6/http";
import { check, sleep } from "k6";

const MODE = __ENV.MODE || "fixed";
const VUS = Number(__ENV.VUS || 1);
const DURATION = __ENV.DURATION || "60s";
const SLEEP = Number(__ENV.SLEEP || 0);
const PEAK_VUS = Number(__ENV.PEAK_VUS || 30);
const MODEL_URL = __ENV.MODEL_URL || "http://localhost:8081";

export const options = {
  noConnectionReuse: true,
  scenarios: MODE === "hpa" ? {
    ramp: {
      executor: "ramping-vus",
      startVUs: 1,
      stages: [
        { duration: "30s", target: PEAK_VUS },
        { duration: "3m", target: PEAK_VUS },
        { duration: "30s", target: 0 },
      ],
    },
  } : {
    fixed: {
      executor: "constant-vus",
      vus: VUS,
      duration: DURATION,
    },
  },
  thresholds: {
    http_req_failed: ["rate<0.05"],
    http_req_duration: ["p(95)<2000"],
  },
};

export default function () {
  const payload = JSON.stringify({
    idpozo: 999999998,
    fecha_origen: "2026-09",
    horizonte: 1,
    prod_origen: 100.0,
    promedio_6m_anterior: 120.0,
    antiguedad_meses: 24
  });

  const res = http.post(`${MODEL_URL}/predict`, payload, {
    headers: { "Content-Type": "application/json" },
  });

  check(res, { "predict 200": (r) => r.status === 200 });

  if (SLEEP > 0) sleep(SLEEP);
}
