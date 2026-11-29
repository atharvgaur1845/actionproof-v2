// Reads a JSON list of cases on stdin, prints the JS module's outputs as JSON (used by tests/test_site_v5_math.py).
const HW = require("../js/hiddenworld.js");
let inp = "";
process.stdin.on("data", (d) => (inp += d));
process.stdin.on("end", () => {
  const cases = JSON.parse(inp);
  const out = cases.map((cs) => {
    let pb = HW.verification(cs.problem);
    if (cs.lam) pb = HW.rescaleStates(pb, cs.lam);
    const b = HW.bernstein(pb, cs.G, cs.law, cs.est, cs.eps);
    return { b, U: HW.UfromB(b, cs.pi), endpoint: HW.endpoint(b, cs.pi), delta_q: pb.deltaQ(), vote: pb.vote(),
             J0: pb.J(0), J1: pb.J(1), w: pb.w };
  });
  process.stdout.write(JSON.stringify(out));
});
