"""Replays a real chat through the real L1, L2, L3, Store and checks the design after every message. Saved answers only."""
import sys,tempfile,collections; sys.path[:0]=['research/04-topic-loading/scripts']
import shared
from common import decision
from common.cards import CachedCards
from common.data import realmem,realmem_facts,stretch
from common.embed_cache import CachedGemma
from prism import *
from prism.context_manager import is_bare_followup
size=int(sys.argv[1]); restart=int(sys.argv[2])
class Saved(CachedCards):
    def _get_client(self): raise SystemExit('a card is not saved')
whole,_=realmem(('Lin_Wanyu',))[0]; chat=stretch(whole,0,238,realmem_facts('Lin_Wanyu')); g=CachedGemma(whole.id); K='realmem-Lin_Wanyu-0-250'
C=collections.Counter(); bad=[]
class Spy(ContextManager):
    def _search(self,m,s):
        r=super()._search(m,s); C['searches']+=1; self.found=r[1]; return r
    def _select_topics(self,m,sc,a):
        self.found=None; self.before=(len(self.l2),self.l1.used_tokens+m.tokens); r=super()._select_topics(m,sc,a); self.sel=r; return r
def make(store):
    d=decision.CachedDecider(K,offline=True)
    return Spy(l1=L1(size),l2=L2(),topics=TopicTable(),page_table=PageTable(),segmenter=d,router=d,card_writer=Saved(K),needed_threshold=.5,min_score=.3,load_by_topic=True,l3=L3(embedder=g,path=store.l3_path,collection=store.l3_collection),store=store)
def ok(name,cond,info=''):
    C['checks']+=1
    if not cond: bad.append((name,info))
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    st=Store('t',tmp); m=make(st); said=[]
    for i,t in enumerate(chat.turns):
        if i==restart:
            m.close(); st=Store('t',tmp); m=make(st); C['restarts']+=1
        if t.role=='user':
            m.sel=[]; m.found=None; m.drain_events(); out=m.prepare_context(t.content); ev=m.drain_events(); said.append((t.role,t.content)); f=is_bare_followup(t.content)
            for e in ev:
                if e.startswith('move page'): C[e.split(': ')[1]]+=1
            if f: C['short follow-ups, no search']+=1
            elif m.found is None:
                C['nothing in L2 and room, no search']+=1; ok('search skipped only when nothing is missing',m.before[0]==0 and m.before[1]<=.85*size,i)
            else:
                top=m.found[:3]; C['turns with search then topics']+=1
                ok('at most 3 hits first',m._last_hits==set(top),i)
                missing=[s for s in top if m.page_table.where(s)!='L1']
                C['top-3 hits']+=len(top); C['top-3 hits in L1']+=len(top)-len(missing)
                ok('a top hit is only left out for space',all(any(f'no room for page {s} ' in e for e in ev) for s in missing),(i,missing))
                ok('hits come before topic pages',m.sel[:len(top)-len(missing)]==[s for s in top if s not in missing],i)
                rest=[s for s in m.sel if s not in top]; sc=m.last_scores; tid=[m._page(s).topic_id for s in rest]
                ok('topics in falling score',all(sc.get(a,0)>=sc.get(b,0) for a,b in zip(tid,tid[1:])),i)
                ok('chosen pages are in L1',all(m.page_table.where(s)=='L1' for s in m.sel),i)
                ok('the newest message is last',out[-1].content==t.content,i)
        else: m.record_reply(t.content,t.role); said.append((t.role,t.content)); [C.update([e.split(': ')[1]]) for e in m.drain_events() if e.startswith('move page')]
        A,B={p.seq for p in m.l1.pages()},{p.seq for p in m.l2.pages()}
        ok('no page in both layers',not A&B,i); ok('no page lost',A|B==set(range(m._next_seq)),i)
        ok('page table is right',all(m.page_table.where(s)=='L1' for s in A) and all(m.page_table.where(s)=='L2' for s in B),i)
        ok('L1 never over its size',m.l1.used_tokens<=size,i)
        ok('every message kept word for word',[(x.role,x.content) for p in sorted(m._all_pages(),key=lambda p:p.seq) for x in p.data]==said,i)
        ok('every closed page is in L3',{x['seq'] for x in m.l3._collection.get(include=['metadatas'])['metadatas']}=={p.seq for p in m._all_pages() if not p.is_open},i) if i%10==0 or i==237 else None
        ok('every page in one topic',sorted(s for x in m.topics.all() for s in x.page_seqs)==list(range(m._next_seq)),i)
        ok('every closed topic has a card',all(x.card.covered_through>=max(x.page_seqs) for x in m.topics.closed_topics()),i); ok('saved',m.save_error is None,i)
    print(size,'pages',m._next_seq,'topics',len(m.topics.all()),'L1',len(A),'L2',len(B),dict(C),'\n   PROBLEMS:',len(bad),bad[:6]); m.close(); del m
