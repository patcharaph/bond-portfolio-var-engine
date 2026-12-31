const fs=require("fs"),vm=require("vm"),assert=require("assert");
const H=fs.readFileSync(process.argv[2],"utf8"),hist=JSON.parse(H.match(/<script id="history-data" type="application\/json">([\s\S]*?)<\/script>/)[1]),script=H.match(/<script id="risk-engine">([\s\S]*?)<\/script>/)[1];
const ctx={module:{exports:{}}};vm.runInNewContext(script,ctx);const engine=ctx.module.exports;
const bonds=[1,2,3].map(mat=>({face:100e6,coupon:.03,mat})),rates=[.03,.03,.03];
const r=engine.calculate(bonds,rates,hist,.99),expected=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
const near=(a,b,t=.02)=>assert.ok(Math.abs(a-b)<=t,"actual "+a+" expected "+b);
near(r.pv,expected.pv);near(r.full.var,expected.var);near(r.full.es,expected.es);near(r.full.worst,expected.worst);near(r.scenarios[0].full,expected.scenarios[0].pnl);
for(let i=0;i<250;i++){near(r.scenarios[i].full,expected.scenarios[i].pnl);r.scenarios[i].newValues.forEach((v,j)=>near(v,expected.scenarios[i].values[j]));}
near(r.full.mass,2.5);near(r.full.tail[2].weight,.5);const s95=engine.calculate(bonds,rates,hist,.95);near(s95.full.mass,12.5);assert(s95.full.var<r.full.var);assert(s95.full.es<r.full.es);
const zero=engine.calculate([bonds[0],bonds[1],{...bonds[2],face:0}],rates,hist,.99);near(zero.pv,200e6);assert(zero.full.var!==r.full.var);
const noShock=engine.calculate(bonds,rates,Array.from({length:251},()=>rates),.99);near(noShock.full.var,0);near(noShock.full.es,0);
assert.throws(()=>engine.calculate(bonds,[NaN,.03,.03],hist,.99));assert.throws(()=>engine.calculate(bonds.map(b=>({...b,face:0})),rates,hist,.99));
console.log("PASS: Excel parity (250 P&Ls, 750 bond PVs), 95%, zero exposure, zero shocks, invalid inputs.");
console.log(JSON.stringify({pv:r.pv,var:r.full.var,es:r.full.es,worst:r.full.worst,keyRateVar:r.linear.var,keyRateES:r.linear.es,var95:s95.full.var,es95:s95.full.es,zeroBondCVar:zero.full.var,zeroBondCES:zero.full.es},null,2));