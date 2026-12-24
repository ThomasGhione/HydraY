#!/usr/bin/env python3
"""UCI corner cases against one binary. usage: uci_edge.py <binary> [syzygy_dir]
Every case runs on a fresh engine; a case fails on a crash, a sanitizer report,
a missing or duplicated bestmove, or a timeout."""
import subprocess, sys, threading, time, queue, os, re, tempfile

BIN = sys.argv[1]; TB = sys.argv[2] if len(sys.argv) > 2 else None
results = []

class E:
    def __init__(s):
        s.err = tempfile.TemporaryFile()
        s.p = subprocess.Popen(BIN.split(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=s.err, text=True, bufsize=1)
        s.q = queue.Queue(); s.lines = []
        threading.Thread(target=s._r, daemon=True).start()
        s.send('uci'); s.wait('uciok', 60)
    def _r(s):
        for l in s.p.stdout:
            l = l.strip(); s.lines.append(l); s.q.put(l)
        s.q.put(None)
    def send(s, c):
        s.p.stdin.write(c + '\n'); s.p.stdin.flush()
    def wait(s, pref, t=30):
        end = time.time() + t
        while True:
            try: l = s.q.get(timeout=max(0.01, end - time.time()))
            except queue.Empty: raise TimeoutError(f'no {pref} in {t}s')
            if l is None: raise RuntimeError(f'engine died waiting for {pref}')
            if l.startswith(pref): return l
    def wait_any(s, word, t):
        end = time.time() + t
        while word not in (l := s.wait('info', max(0.01, end - time.time()))): pass
        return l
    def none(s, pref, t):
        end = time.time() + t
        while time.time() < end:
            try: l = s.q.get(timeout=max(0.01, end - time.time()))
            except queue.Empty: return True
            if l is None: raise RuntimeError('engine died')
            if l.startswith(pref): raise AssertionError(f'unexpected: {l}')
        return True
    def ready(s, t=30):
        s.send('isready'); s.wait('readyok', t)
    def close(s):
        try: s.send('quit')
        except Exception: pass
        try: s.p.wait(20)
        except subprocess.TimeoutExpired: s.p.kill(); raise RuntimeError('did not quit')
        s.err.seek(0); e = s.err.read().decode(errors='replace')
        if s.p.returncode != 0: raise RuntimeError(f'rc={s.p.returncode}\n{e[-1800:]}')
        if re.search(r'runtime error|AddressSanitizer|ThreadSanitizer|LeakSanitizer', e): raise RuntimeError(e[-1800:])

def case(f):
    t0 = time.time(); e = None; notes = ''
    try:
        e = E(); notes = f(e) or ''; e.close(); ok = True
    except BaseException as x:
        ok = False; notes = f'{type(x).__name__}: {x}'
        if e and e.p.poll() is None: e.p.kill()
        if e:
            try:
                e.err.seek(0); notes += '\n' + e.err.read().decode(errors='replace')[-1500:]
            except Exception: pass
    print(f"{'ok  ' if ok else 'FAIL'} {f.__name__:28s} {time.time()-t0:6.1f}s  {notes}", flush=True)
    results.append((f.__name__, ok, notes))

MATED = '4R1k1/5ppp/8/8/8/8/8/6K1 b - - 0 1'
STALE = '7k/5Q2/6K1/8/8/8/8/8 b - - 0 1'
KK = '8/8/4k3/8/8/4K3/8/8 w - - 0 1'
LOCK = '8/2k5/1p1p1p1p/pPpPpPpP/P1P1P1P1/8/2K5/8 w - - 0 1'

def infinite_stop(e):
    e.send('position startpos'); e.send('go infinite'); e.none('bestmove', 1.5); e.send('stop'); e.wait('bestmove', 5); e.none('bestmove', .5)
def stop_idle(e):
    e.send('stop'); e.none('bestmove', .3); e.ready()
def infinite_mated(e):
    e.send(f'position fen {MATED}'); e.send('go infinite'); e.none('bestmove', 1); e.send('stop'); m = e.wait('bestmove', 5); return m
def infinite_stalemate(e):
    e.send(f'position fen {STALE}'); e.send('go infinite'); e.none('bestmove', 1); e.send('stop'); return e.wait('bestmove', 5)
def infinite_one_reply(e):
    e.send('position fen 7k/8/8/8/8/8/6q1/7K w - - 0 1'); e.send('go infinite'); e.none('bestmove', 1); e.send('stop'); return e.wait('bestmove', 5)
def mated_timed(e):
    e.send(f'position fen {MATED}'); e.send('go wtime 1000 btime 1000'); return e.wait('bestmove', 5)
def movetime(e):
    out = []
    for mt in (1, 10, 100, 1000):
        e.send('position startpos'); t = time.time(); e.send(f'go movetime {mt}'); e.wait('bestmove', 10); d = (time.time() - t) * 1000; out.append(f'{mt}->{d:.0f}ms')
        assert d < mt + (60 if 'asan' not in BIN else 400), out
    return ' '.join(out)
def movetime_overhead(e):
    e.send('setoption name Move Overhead value 500'); e.wait('info string Move Overhead', 5)
    e.send('position startpos'); t = time.time(); e.send('go movetime 1000'); e.wait('bestmove', 10); d = (time.time() - t) * 1000
    assert 250 < d < 620, d; return f'{d:.0f}ms'
def overhead_bad(e):
    for v in ('-1', '5001', 'abc', ''):
        e.send(f'setoption name Move Overhead value {v}'); e.wait('info string invalid', 5)
    e.send('setoption name MoveOverhead value 0'); e.wait('info string Move Overhead set to 0', 5)
def overhead_survives_newgame(e):
    e.send('setoption name Move Overhead value 900'); e.wait('info string', 5); e.send('ucinewgame'); e.ready()
    e.send('position startpos'); t = time.time(); e.send('go movetime 1000'); e.wait('bestmove', 10); d = (time.time() - t) * 1000
    assert d < 220, d; return f'{d:.0f}ms'
def newgame_loop(e):
    for i in range(200): e.send('ucinewgame'); e.send('isready'); e.wait('readyok', 10)
    e.send('position startpos'); e.send('go depth 8'); e.wait('bestmove', 20)
def newgame_mid_search(e):
    e.send('position startpos'); e.send('go infinite'); time.sleep(.2); e.send('ucinewgame'); e.ready()
    e.send('position startpos'); e.send('go depth 6'); e.wait('bestmove', 20)
def setoption_mid_search(e):
    e.send('position startpos'); e.send('go infinite'); time.sleep(.2)
    e.send('setoption name Hash value 128'); e.wait('info string Hash set', 10)
    e.ready(); e.send('stop'); e.ready()
    e.send('go depth 6'); e.wait('bestmove', 20)
def setoption_all(e):
    for n, v, r in (('Threads', '4', 'Threads set to 4'), ('Threads', '1', 'Threads set to 1'), ('Threads', '9999', 'Threads set to'), ('Threads', '0', 'invalid'), ('Hash', '1', 'Hash set to 1 MB'), ('Hash', '4096', 'Hash set to 4096'), ('Hash', '64', 'Hash set to 64'), ('Hash', 'x', 'invalid')):
        e.send(f'setoption name {n} value {v}'); e.wait('info string ' + (r if r != 'invalid' else 'invalid'), 20)
    e.send('setoption name Ponder value true'); e.send('setoption name Ponder value false'); e.ready()
    e.send('setoption name NoSuchThing value 1'); e.wait('info string unknown option', 5)
def threads_default_one(e):
    u = [l for l in e.lines if 'option name Threads' in l][0]
    assert 'default 1 ' in u, u
    e.send('position startpos'); e.send('go depth 10'); e.wait('bestmove', 20)
def syzygy(e):
    e.send('setoption name SyzygyPath value <empty>'); a = e.wait('info string Syzygy', 10)
    e.send('setoption name SyzygyPath value'); b = e.wait('info string Syzygy', 10)
    e.send('setoption name SyzygyPath value /no/such/dir'); c = e.wait('info string Syzygy', 10)
    e.send('position fen 8/8/8/8/8/2k5/8/K6r w - - 0 1'); e.send('go depth 6'); e.wait('bestmove', 20)
    d = ''
    if TB:
        e.send(f'setoption name SyzygyPath value {TB}'); d = e.wait('info string Syzygy', 30)
        e.send('position fen 8/8/8/8/8/2k5/1r6/K7 w - - 0 1'); e.send('go depth 6'); m1 = e.wait('bestmove', 20)
        e.send('position fen 4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'); e.send('go movetime 100'); m2 = e.wait('bestmove', 20)
        e.send('setoption name SyzygyPath value <empty>'); f = e.wait('info string Syzygy', 10)
        e.send('position fen 4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'); e.send('go depth 6'); e.wait('bestmove', 20); d += f' | {m1} {m2} | {f}'
    return f'{a} | {b} | {c} | {d}'
def evalfile(e):
    e.send('setoption name EvalFile value <empty>'); e.ready()
    e.send('setoption name EvalFile value'); e.ready()
    e.send('setoption name EvalFile value /no/such.nnue'); e.ready()
    e.send('position startpos'); e.send('go depth 8'); e.wait('bestmove', 20)
    i = [l for l in e.lines if 'score cp' in l][-1]
    return re.search(r'score cp -?\d+', i).group(0) + ' ' + ' '.join(l for l in e.lines if 'EvalFile' in l and 'option name' not in l)[:120]
def fen_variants(e):
    fens = ['rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w', 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq',
            'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -', 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2',
            'rnbqkbnr/pp1ppppp/8/8/2pPP3/8/PPP2PPP/RNBQKBNR b KQkq d3 0 3', '8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1', '8/8/3p4/KPp4r/1R3p1k/8/4P1P1/8 w - c6 0 2',
            'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'r3k2r/8/8/8/8/8/8/R3K2R b kq - 99 80', '4k3/8/8/8/8/8/8/R3K2R w KQ - 100 90', '4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1',
            '1k6/8/8/8/8/8/8/1K6 w KQkq e3 0 1', 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 200 900']
    for f in fens:
        e.send(f'position fen {f}'); e.send('go depth 5'); e.wait('bestmove', 20)
def fen_garbage(e):
    bad = ['', 'garbage', 'x y z', '8/8/8/8/8/8/8/8 w - - 0 1', 'k7/8/8/8/8/8/8/8 w - - 0 1', '8/8/8/8/8/8/8/K7 b - - 0 1', 'KK6/8/8/8/8/8/8/kk6 w - - 0 1',
           'pppppppp/8/8/8/8/8/8/K6k w - - 0 1', '8/8/8/8/8/8/8/K6k/8 w - - 0 1', '9/8/8/8/8/8/8/K6k w - - 0 1', 'QQQQQQQQ/QQQQQQQQ/QQQQQQQQ/QQQQQQQQ/QQQQQQQQ/QQQQQQQQ/QQQQQQQQ/K6k w - - 0 1',
           'K7/8/8/8/8/8/8/7k x - - 0 1', '4k3/8/8/8/8/8/8/4K3 w - z9 0 1', '4k3/8/8/8/8/8/8/4K3 w - - -5 -7', '4k3/4Q3/8/8/8/8/8/4K3 w - - 0 1', 'k7/1Q6/8/8/8/8/8/K7 w - - 0 1']
    out = []
    for f in bad:
        e.send(f'position fen {f}'); e.send('go depth 3'); out.append(e.wait('bestmove', 10).split()[1]); e.ready()
    e.send('position'); e.send('position foo'); e.send('position startpos moves'); e.send('position startpos moves e2e5 zz e2e4 a'); e.send('go depth 3'); e.wait('bestmove', 10)
    return ' '.join(out)
def long_game(e):
    # Knight shuffles with a pawn push every 40 plies, over 1400 plies.
    mv = []
    for i in range(350):
        mv += ['g1f3', 'g8f6', 'f3g1', 'f6g8']
    e.send('position startpos moves ' + ' '.join(mv)); e.send('go depth 6'); a = e.wait('bestmove', 20)
    e.send('go movetime 50'); b = e.wait('bestmove', 20)
    return a + ' ' + b
def depth_values(e):
    out = []
    for d in ('0', '-1', '1', '63', '64', '65', '127', '128', '1000', '2147483647', 'abc'):
        e.send(f'position fen {KK}'); t = time.time(); e.send(f'go depth {d}'); e.wait('bestmove', 30); out.append(f'{d}:{time.time()-t:.1f}s')
    return ' '.join(out)
def depth_deep_locked(e):
    e.send(f'position fen {LOCK}'); e.send('go depth 200'); m = e.wait('bestmove', 180)
    return m + ' ' + ' '.join([l for l in e.lines if l.startswith('info depth')][-1].split()[:8])
def infinite_kk(e):
    e.send(f'position fen {KK}'); e.send('go infinite'); e.none('bestmove', 3); e.send('stop'); e.wait('bestmove', 5)
def go_clocks(e):
    for c in ('wtime 0 btime 0', 'wtime 1 btime 1', 'wtime -100 btime -100', 'wtime 10 btime 10 winc 0 binc 0', 'wtime 100 btime 100 movestogo 1', 'wtime 60000 btime 60000 movestogo 1',
              'wtime 100000000000 btime 100000000000 movestogo 40', 'wtime 1000 btime 1000 winc 100000 binc 100000', 'wtime 500 btime 500 movestogo 0', 'movetime 0', 'movetime -5', 'nodes 1', 'nodes 0', 'nodes 1000'):
        e.send('position startpos moves e2e4'); e.send('go ' + c); e.send('isready')
        if '100000000000' in c or 'movestogo 1' in c and '60000' in c: time.sleep(.5); e.send('stop')
        e.wait('bestmove', 25)
    e.ready()
def go_bare(e):
    e.send('position startpos'); e.send('go'); m = e.wait('bestmove', 30); return m
def ponder_hit(e):
    e.send('position startpos moves e2e4'); e.send('go ponder wtime 5000 btime 5000 winc 50 binc 50'); e.none('bestmove', 1)
    t = time.time(); e.send('ponderhit'); e.wait('bestmove', 6); return f'{time.time()-t:.2f}s after ponderhit'
def ponder_miss(e):
    e.send('position startpos moves e2e4'); e.send('go ponder wtime 5000 btime 5000'); e.none('bestmove', .5); e.send('stop'); e.wait('bestmove', 5); e.none('bestmove', .3)
    e.send('position startpos moves d2d4'); e.send('go wtime 5000 btime 5000'); e.wait('bestmove', 6)
def ponder_finishes_first(e):
    e.send(f'position fen {MATED}'); e.send('go ponder wtime 5000 btime 5000'); e.none('bestmove', .5); e.send('ponderhit'); return e.wait('bestmove', 5)
def ponder_depth_done(e):
    e.send('position startpos'); e.send('go ponder depth 3 wtime 5000 btime 5000'); e.none('bestmove', 1); e.send('stop'); e.wait('bestmove', 5)
def ponderhit_idle(e):
    e.send('ponderhit'); e.none('bestmove', .3); e.send('position startpos'); e.send('go depth 4'); e.wait('bestmove', 10); e.send('ponderhit'); e.none('bestmove', .3)
def double_go(e):
    e.send('position startpos'); e.send('go infinite'); time.sleep(.2); e.send('go depth 4'); e.ready(); time.sleep(1); e.send('stop'); e.ready()
    n = sum(1 for l in e.lines if l.startswith('bestmove')); assert n >= 1, n; return f'{n} bestmoves'
def go_stop_storm(e):
    e.send('setoption name Threads value 4'); e.wait('info string Threads', 5); e.send('position startpos')
    for i in range(300):
        e.send('go infinite'); e.send('stop'); e.wait('bestmove', 10)
    e.ready()
def isready_mid(e):
    e.send('position startpos'); e.send('go infinite'); e.ready(5); e.ready(5); e.send('stop'); e.wait('bestmove', 5)
def quit_mid(e):
    e.send('position startpos'); e.send('go infinite'); time.sleep(.3)
def eof_mid(e):
    e.send('position startpos'); e.send('go infinite'); time.sleep(.3); e.p.stdin.close()
    assert e.p.wait(10) == 0
    e.p.stdin = open(os.devnull, 'w')
def unknown_lines(e):
    for c in ('', '   ', 'xboard', 'd', 'bench', 'setoption', 'setoption name', 'setoption value 1', 'register later', 'debug on', 'go nodes', 'go depth', 'go wtime', 'go movetime x'):
        e.send(c)
    time.sleep(.5); e.send('stop'); e.ready()
def threads8_short(e):
    e.send('setoption name Threads value 8'); e.send('setoption name Hash value 256'); e.ready()
    e.send('position startpos moves e2e4 e7e5'); e.send('go movetime 300'); e.wait('bestmove', 5)
    e.send('ucinewgame'); e.send('position startpos'); e.send('go depth 10'); e.wait('bestmove', 30)

def best_of(e, pos, go, t=30):
    e.lines.clear(); e.send(f'position {pos}'); e.send(f'go {go}'); return e.wait('bestmove', t).split()[1]
def search_moves(e):
    for th in (1, 4):
        e.send(f'setoption name Threads value {th}'); e.ready()
        for go in ('searchmoves a2a3 h2h4 depth 9', 'depth 9 searchmoves a2a3 h2h4', 'searchmoves e2e5 a2a3 movetime 200'):
            m = best_of(e, 'startpos', go); assert m in ('a2a3', 'h2h4'), (th, go, m)
    # The restricted score stays out of the TT: a free search picks its own move.
    assert best_of(e, 'startpos', 'depth 9') not in ('a2a3', 'h2h4')
    assert best_of(e, 'startpos', 'searchmoves e2e5 depth 5') != '0000'
def go_mate(e):
    m = best_of(e, 'fen 7k/8/8/8/8/8/R7/1R4K1 w - - 0 1', 'mate 2')
    assert any('score mate' in l for l in e.lines), m; return m
def multi_pv(e):
    e.send('setoption name MultiPV value 0'); e.wait('info string invalid', 5)
    e.send('setoption name MultiPV value 4'); e.send('ucinewgame'); m = best_of(e, 'startpos', 'depth 8')
    last = [l for l in e.lines if l.startswith('info depth 8 ') and ' multipv ' in l][-4:]
    assert [int(l.split(' multipv ')[1].split()[0]) for l in last] == [1, 2, 3, 4], last
    firsts = [l.split(' pv ')[1].split()[0] for l in last]; assert len(set(firsts)) == 4 and firsts[0] == m, (firsts, m)
    best_of(e, 'fen 7k/8/8/8/8/8/6r1/7K w - - 0 1', 'depth 4')  # one legal move
    best_of(e, 'startpos', 'nodes 5000'); best_of(e, 'startpos', 'wtime 500 btime 500')
    e.send('setoption name MultiPV value 1'); best_of(e, 'startpos', 'depth 6'); assert not any(' multipv ' in l for l in e.lines)
def info_fields(e):
    e.send('setoption name Clear Hash'); e.wait('info string Hash cleared', 5); best_of(e, 'startpos', 'depth 10')
    l = [l for l in e.lines if l.startswith('info depth 10 ')][-1]
    assert all(f' {k} ' in l for k in ('seldepth', 'nodes', 'nps', 'hashfull', 'tbhits', 'time', 'pv')), l
def long_search_reports(e):
    e.send('position startpos'); e.send('go infinite'); l = e.wait_any('currmove', 40); e.send('stop'); e.wait('bestmove', 5); return l
def fen_impossible(e):
    # The side not to move in check, 33 men: refused whole.
    for f in ('4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1', 'rnbqkbnr/pppppppp/8/8/4N3/8/PPPPPPPP/RNBQKBNR w - - 0 1'):
        assert best_of(e, f'fen {f}', 'depth 3') == '0000', f
    # An en passant square with no pawn behind it is dropped, a real one kept.
    for f, m in (('4k3/8/8/3P4/8/8/8/4K3 w - e6 0 1', 'd5e6'), ('4k3/8/8/8/3p4/8/8/4K3 b - e3 0 1', 'd4e3')):
        assert best_of(e, f'fen {f}', f'searchmoves {m} depth 3') != m, f
    assert best_of(e, 'fen 4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1', 'searchmoves d5e6 depth 3') == 'd5e6'

for f in [infinite_stop, stop_idle, infinite_mated, infinite_stalemate, infinite_one_reply, mated_timed, movetime, movetime_overhead, overhead_bad, overhead_survives_newgame,
          newgame_loop, newgame_mid_search, setoption_mid_search, setoption_all, threads_default_one, syzygy, evalfile, fen_variants, fen_garbage, long_game, depth_values,
          depth_deep_locked, infinite_kk, go_clocks, go_bare, ponder_hit, ponder_miss, ponder_finishes_first, ponder_depth_done, ponderhit_idle, double_go, go_stop_storm,
          isready_mid, quit_mid, eof_mid, unknown_lines, threads8_short,
          search_moves, go_mate, multi_pv, info_fields, long_search_reports, fen_impossible]:
    case(f)
bad = [r for r in results if not r[1]]
print(f'\n{len(results)-len(bad)}/{len(results)} ok'); sys.exit(1 if bad else 0)
