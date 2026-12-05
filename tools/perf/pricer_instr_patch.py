import sys,re
p=sys.argv[1]; s=open(p).read()
old="""    pub fn price_ms(&self, ranks: &[RankBatch]) -> Result<f64, String> {
        let metrics = self.encode_ranks(ranks)?;"""
new="""    pub fn price_ms(&self, ranks: &[RankBatch]) -> Result<f64, String> {
        let __t0 = std::time::Instant::now();
        let __r = self.price_ms_inner(ranks);
        let __dt = __t0.elapsed().as_nanos() as u64;
        perf_instr::record(ranks, __dt);
        __r
    }

    fn price_ms_inner(&self, ranks: &[RankBatch]) -> Result<f64, String> {
        let metrics = self.encode_ranks(ranks)?;"""
assert old in s; s=s.replace(old,new)
s+='''
// PERF-SURVEY INSTRUMENTATION (never commit)
mod perf_instr {
    use inference_lab::compute::RankBatch;
    use std::collections::HashSet;
    use std::sync::Mutex;
    type Key = Vec<(u32, u32, u32, u32, u32)>;
    #[derive(Default)]
    struct S { calls: u64, ns: u64, keys: HashSet<Key>, cls: [u64; 4], cls_keys: [HashSet<Key>; 4] }
    static ST: Mutex<Option<S>> = Mutex::new(None);
    pub fn record(ranks: &[RankBatch], ns: u64) {
        let key: Key = ranks.iter().map(|r| (r.num_prefill_requests, r.sum_prefill_tokens, r.sum_prefill_kv_tokens, r.num_decode_requests, r.sum_decode_kv_tokens)).collect();
        let pf = ranks.iter().any(|r| r.num_prefill_requests > 0);
        let dc = ranks.iter().any(|r| r.num_decode_requests > 0);
        let c = match (pf, dc) { (true, false) => 0, (false, true) => 1, (true, true) => 2, _ => 3 };
        let mut g = ST.lock().unwrap();
        let s = g.get_or_insert_with(S::default);
        s.calls += 1; s.ns += ns; s.cls[c] += 1; s.cls_keys[c].insert(key.clone()); s.keys.insert(key);
        if s.calls % 500_000 == 0 { dump(s); }
    }
    fn dump(s: &S) {
        eprintln!("PERFINSTR calls={} distinct={} pricer_s={:.3} cls_calls(pf,dec,mix,idle)={:?} cls_distinct={:?}", s.calls, s.keys.len(), s.ns as f64 / 1e9, s.cls, s.cls_keys.iter().map(|k| k.len()).collect::<Vec<_>>());
    }
    pub fn final_dump() { if let Some(s) = ST.lock().unwrap().as_ref() { dump(s); } }
}
impl Drop for AisimPricer { fn drop(&mut self) { perf_instr::final_dump(); } }
'''
open(p,"w").write(s)
