import numpy as np, math, time
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree, dijkstra
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

def kmeans_centers(people, peaks, k, alpha=1.0, trim=0.92, iters=80, seed=0):
    X=np.array(people,float); P=np.array(peaks,float)
    w=X[:,2]**alpha
    order=np.argsort(-X[:,2]); cum=np.cumsum(X[order,2])/X[:,2].sum()
    keep=order[cum<=trim]
    Xk, wk = X[keep,:2], w[keep]
    rng=np.random.default_rng(seed)
    C=[Xk[np.argmax(wk)]]; d2=((Xk-C[0])**2).sum(1)
    for _ in range(k-1):
        p=wk*d2; s=p.sum()
        if s<=0: break
        i=rng.choice(len(Xk),p=p/s); C.append(Xk[i])
        d2=np.minimum(d2,((Xk-Xk[i])**2).sum(1))
    C=np.array(C,float)
    for _ in range(iters):
        D=cdist(Xk,C); lab=np.argmin(D,1); new=C.copy()
        for j in range(len(C)):
            m=lab==j
            if m.any(): new[j]=(Xk[m]*wk[m,None]).sum(0)/wk[m].sum()
        if np.max(np.abs(new-C))<1e-6: C=new; break
        C=new
    d=cKDTree(P).query(C)[0]
    C=C[d>1.0]
    # dedupe close centers
    keep=[]
    for c in C:
        if all(np.hypot(*(c-q))>0.6 for q in keep): keep.append(c)
    return np.vstack([P,np.array(keep)]) if keep else P

def candidate_edges(V, npeaks, maxlen=10.0, knn=8, pairdist=7.0):
    e=set(); del_edges=set()
    try:
        tri=Delaunay(V)
        for t in tri.simplices:
            for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])):
                del_edges.add((min(a,b),max(a,b)))
        e|=del_edges
    except Exception: pass
    kk=min(knn+1,len(V))
    d,idx=cKDTree(V).query(V,k=kk)
    for i in range(len(V)):
        for j in idx[i,1:]: e.add((min(i,int(j)),max(i,int(j))))
    # all pairs within pairdist
    pairs=cKDTree(V).query_pairs(pairdist)
    for a,b in pairs: e.add((min(a,b),max(a,b)))
    # peak-peak within maxlen
    for a,b in cKDTree(V[:npeaks]).query_pairs(maxlen):
        e.add((min(a,b),max(a,b)))
    M=minimum_spanning_tree(cdist(V,V)).tocoo()
    mst={(min(int(a),int(b)),max(int(a),int(b))) for a,b in zip(M.row,M.col)}
    Mp=minimum_spanning_tree(cdist(V[:npeaks],V[:npeaks])).tocoo()
    mst|={(min(int(a),int(b)),max(int(a),int(b))) for a,b in zip(Mp.row,Mp.col)}
    # keep knn edges regardless of length (outliers need 2+ connections), cap the rest
    kk2=min(5,len(V)); d2,idx2=cKDTree(V).query(V,k=kk2)
    knn_keep=set()
    for i in range(len(V)):
        for j in idx2[i,1:]: knn_keep.add((min(i,int(j)),max(i,int(j))))
    e={x for x in e if np.hypot(*(V[x[0]]-V[x[1]]))<=maxlen} | mst | knn_keep | del_edges
    return sorted(e)

class Net:
    def __init__(self, V, edges, people, npeaks):
        self.V=np.array(V,float); self.E=np.array(edges,int); self.npeaks=npeaks
        self.N=len(V); self.M=len(edges)
        self.w=np.hypot(*(self.V[self.E[:,0]]-self.V[self.E[:,1]]).T)
        X=np.array(people,float); self.X=X; self.pop=X[:,2]; self.totpop=X[:,2].sum()
        # coverage lists
        tree=cKDTree(X[:,:2]); self.cell_tree=tree; self.cov=[]
        for (a,b),w in zip(self.E,self.w):
            mid=(self.V[a]+self.V[b])/2
            cand=tree.query_ball_point(mid, w/2+1.0)
            if cand:
                cand=np.array(cand); P=X[cand,:2]; A=self.V[a]; B=self.V[b]; AB=B-A
                t=np.clip(((P-A)@AB)/max(AB@AB,1e-12),0,1)
                dist=np.hypot(*(P-(A+t[:,None]*AB)).T)
                cand=cand[dist<=1.0]
            self.cov.append(np.array(cand,int))
        rows=[]; cols=[]
        for ei,c in enumerate(self.cov):
            rows += [ei]*len(c); cols += list(c)
        self.cov_mat=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(self.M,len(X)))
        self.peak_euclid=cdist(self.V[:npeaks],self.V[:npeaks])
        nn=np.sort(self.peak_euclid+np.eye(npeaks)*1e9,axis=1)[:,0] if npeaks>1 else np.zeros(npeaks)
        self.peak_bridge_w=np.where(nn>9,0.3,np.where(nn>6.5,0.55,1.0))
        iu=np.triu_indices(npeaks,1); self.iu=iu
        self.inv_euclid=1.0/np.maximum(self.peak_euclid[iu],1e-9)
    def adjacency(self, alive):
        idx=np.where(alive)[0]
        a=self.E[idx,0]; b=self.E[idx,1]; w=self.w[idx]
        return csr_matrix((np.r_[w,w],(np.r_[a,b],np.r_[b,a])),shape=(self.N,self.N))
    def detour(self, alive, return_pred=False):
        A=self.adjacency(alive)
        if return_pred:
            D,pred=dijkstra(A,indices=list(range(self.npeaks)),return_predecessors=True)
        else:
            D=dijkstra(A,indices=list(range(self.npeaks)))
        vals=D[self.iu[0],self.iu[1]]*self.inv_euclid
        if not np.all(np.isfinite(vals)): 
            return (np.inf,pred,D) if return_pred else np.inf
        m=float(vals.mean())
        return (m,pred,D) if return_pred else m
    def bridges_peak_km(self, alive):
        """total km of bridges separating >=1 peak from others (all peaks counted). Also bridge edge idx set."""
        adj=[[] for _ in range(self.N)]
        for ei in np.where(alive)[0]:
            a,b=self.E[ei]; adj[a].append((b,ei)); adj[b].append((a,ei))
        disc=[-1]*self.N; low=[0]*self.N; parent_e=[-1]*self.N
        subtree_peaks=[0]*self.N; subtree_pid=[-1]*self.N; timer=[0]; bridges=[]; loose_km=0.0
        # iterative DFS from each component
        for s in range(self.N):
            if disc[s]!=-1 or not adj[s]: 
                if disc[s]==-1: disc[s]=timer[0]; timer[0]+=1; subtree_peaks[s]=1 if s<self.npeaks else 0; subtree_pid[s]=s if s<self.npeaks else -1
                continue
            stack=[(s,iter(adj[s]))]; disc[s]=low[s]=timer[0]; timer[0]+=1
            subtree_peaks[s]=1 if s<self.npeaks else 0; subtree_pid[s]=s if s<self.npeaks else -1
            order=[s]
            while stack:
                u,it=stack[-1]; advanced=False
                for v,ei in it:
                    if ei==parent_e[u]: continue
                    if disc[v]==-1:
                        parent_e[v]=ei; disc[v]=low[v]=timer[0]; timer[0]+=1
                        subtree_peaks[v]=1 if v<self.npeaks else 0; subtree_pid[v]=v if v<self.npeaks else -1
                        stack.append((v,iter(adj[v]))); order.append(v); advanced=True; break
                    else:
                        low[u]=min(low[u],disc[v])
                if not advanced:
                    stack.pop()
                    if stack:
                        p=stack[-1][0]
                        if subtree_peaks[p]==0: subtree_pid[p]=subtree_pid[u]
                        elif subtree_peaks[u]>0: subtree_pid[p]=-2
                        subtree_peaks[p]+=subtree_peaks[u]
                        low[p]=min(low[p],low[u])
                        if low[u]>disc[p]:
                            bridges.append((parent_e[u],subtree_peaks[u],subtree_pid[u],subtree_peaks[s] if False else None))
            if subtree_peaks[s]==0:
                loose_km+=0.5*sum(self.w[ei] for u in order for _,ei in adj[u])
        total_peaks=self.npeaks
        km=0.0; bset=set()
        for ei,sub,pid,_ in bridges:
            bset.add(ei)
            if 0<sub<total_peaks:
                f=1.0
                if sub==1 and pid>=0: f=float(self.peak_bridge_w[pid])
                km+=f*self.w[ei]
        return km,bset,loose_km
    def people_share(self, alive):
        cnt=np.zeros(len(self.X),int)
        for ei in np.where(alive)[0]: cnt[self.cov[ei]]+=1
        return float(self.pop[cnt>0].sum()/self.totpop)
    def metrics(self, alive):
        length=float(self.w[alive].sum())
        bkm,_,loose=self.bridges_peak_km(alive)
        return dict(km=length, people=self.people_share(alive), detour=self.detour(alive),
                    cutoff=bkm/length if length else 1.0, bridge_km=bkm, loose_km=loose, edges=int(alive.sum()))

def greedy_delete(net, PT, DT, CT, wp=1.0, wd=1.0, resort_every=40, verbose=False):
    alive=np.ones(net.M,bool)
    cnt=np.zeros(len(net.X),int)
    for ei in range(net.M): cnt[net.cov[ei]]+=1
    covered=float(net.pop[cnt>0].sum()); length=float(net.w.sum())
    # unique pop per edge
    def unique_pop():
        return net.cov_mat @ (net.pop*(cnt==1))
    def detour_crit():
        # edge usage on peak-pair shortest paths, weighted 1/euclid/npairs
        m,pred,D=net.detour(alive,return_pred=True)
        crit=np.zeros(net.M)
        if not np.isfinite(m): return crit
        emap={(min(a,b),max(a,b)):ei for ei,(a,b) in enumerate(net.E)}
        npairs=len(net.iu[0])
        for i in range(net.npeaks):
            for j in range(i+1,net.npeaks):
                if i==j: continue
                cur=j; guard=0
                while cur!=i and cur>=0 and guard<net.N+5:
                    p=pred[i,cur]
                    if p<0: break
                    ei=emap.get((min(p,cur),max(p,cur)))
                    if ei is not None: crit[ei]+= (1.0/max(net.peak_euclid[i,j],1e-9))/npairs
                    cur=p; guard+=1
        return crit
    tried=np.zeros(net.M,bool)
    while True:
        up=unique_pop(); crit=detour_crit()
        slack_p=max(covered/net.totpop-PT,1e-4)
        # value per km: people share per km relative slack + detour crit per km scaled
        val=(wp*(up/net.totpop)/slack_p + wd*crit/0.02)/np.maximum(net.w,0.05)
        order=[ei for ei in np.argsort(val) if alive[ei] and not tried[ei]]
        if not order: break
        progress=0
        for ei in order[:resort_every]:
            tried[ei]=True
            if covered-up[ei] < PT*net.totpop: continue
            alive[ei]=False
            bkm,_,_=net.bridges_peak_km(alive)
            newlen=length-net.w[ei]
            if bkm > CT*newlen+1e-9:
                alive[ei]=True; continue
            if net.detour(alive) > DT:
                alive[ei]=True; continue
            # accept
            cnt[net.cov[ei]]-=1; covered-=up[ei]; length=newlen; progress+=1
            # up stale within batch: recompute unique for affected? covered check uses stale up (underestimates unique -> may overshoot PT)
            # fix: update up for edges sharing cells: cheap approx recompute up each accept if batch small
            up=unique_pop()
        if verbose: print('  len',round(length),'people',round(covered/net.totpop,3),'alive',alive.sum(),'tried',tried.sum(),flush=True)
        if tried[alive].all(): break
    return alive

def greedy_delete2(net, PT, DT, Bbridge, wp=1.0, wd=1.0, wc=1.0, batch=25, pool=140, verbose=False, start=None):
    alive=np.ones(net.M,bool) if start is None else start.copy()
    cnt=np.zeros(len(net.X),int)
    for ei in np.where(alive)[0]: cnt[net.cov[ei]]+=1
    covered=float(net.pop[cnt>0].sum()); length=float(net.w[alive].sum())
    emap={(min(a,b),max(a,b)):ei for ei,(a,b) in enumerate(net.E)}
    def unique_pop():
        return net.cov_mat @ (net.pop*(cnt==1))
    def crit_and_detour():
        m,pred,D=net.detour(alive,return_pred=True); crit=np.zeros(net.M)
        if not np.isfinite(m): return crit,m
        npairs=len(net.iu[0])
        for i in range(net.npeaks):
            pi=pred[i]
            for j in range(i+1,net.npeaks):
                cur=j; guard=0
                while cur!=i and cur>=0 and guard<net.N+5:
                    p=pi[cur]
                    if p<0: break
                    ei=emap.get((min(p,cur),max(p,cur)))
                    if ei is not None: crit[ei]+=(1.0/max(net.peak_euclid[i,j],1e-9))/npairs
                    cur=p; guard+=1
        return crit,m
    def alt2hop():
        # min 2-hop alternative length for each alive edge (inf if none)
        adj={}
        for ei in np.where(alive)[0]:
            a,b=net.E[ei]; adj.setdefault(a,[]).append((b,net.w[ei])); adj.setdefault(b,[]).append((a,net.w[ei]))
        alt=np.full(net.M,np.inf)
        for ei in np.where(alive)[0]:
            a,b=net.E[ei]; best=np.inf
            # neighbors of a that connect to b
            nb={x:w for x,w in adj.get(b,[])}
            for x,w1 in adj.get(a,[]):
                if x==b: continue
                if x in nb: best=min(best,w1+nb[x])
            alt[ei]=best
        return alt
    tried=np.zeros(net.M,bool)
    bkm,_,_=net.bridges_peak_km(alive)
    while True:
        up=unique_pop(); crit,det=crit_and_detour(); alt=alt2hop()
        slack_p=max(covered/net.totpop-PT,0.005); slack_d=max(DT-det,0.005); slack_c=max(Bbridge-bkm,0.3)
        est_det_inc=crit*np.maximum(np.minimum(alt,net.w*4)-net.w,0)  # cap alt
        # bridge-creation risk approx: no short 2-hop alternative => deletion likely creates bridges
        risk=np.where(np.isfinite(alt), np.maximum(alt/net.w-1.6,0)*net.w*0.5, net.w*1.5)
        cost=(wp*(up/net.totpop)/slack_p + wd*est_det_inc/slack_d + wc*risk/slack_c)
        prio=cost/np.maximum(net.w,0.05)
        cand=[ei for ei in np.argsort(prio) if alive[ei] and not tried[ei]][:pool]
        if not cand: break
        scored=[(prio[ei],ei,0.0) for ei in cand]
        accepted=0
        for _,ei,b2 in scored:
            if accepted>=batch: break
            tried[ei]=True
            if covered-up[ei] < PT*net.totpop: continue
            alive[ei]=False
            b2,_,loose=net.bridges_peak_km(alive)
            if b2 > Bbridge+1e-9 or loose>1e-9:
                alive[ei]=True; continue
            if net.detour(alive) > DT:
                alive[ei]=True; continue
            cnt[net.cov[ei]]-=1; covered-=up[ei]; length-=net.w[ei]; bkm=b2; accepted+=1
            up=unique_pop()
            # b2 for remaining pool stale (bridge creation may grow); recompute bkm exact occasionally
            if accepted%10==0: bkm,_,_=net.bridges_peak_km(alive)
        bkm,_,_=net.bridges_peak_km(alive)
        if verbose: print('  len',round(length),'ppl',round(covered/net.totpop,3),'bkm',round(bkm,1),'alive',int(alive.sum()),'tried',int(tried.sum()),flush=True)
        if accepted==0 and len(cand)<pool: break
        if tried[alive].all(): break
    return alive

def bridge_tree(net, alive):
    """contract 2-edge-connected comps; return comp_id per node, parent/depth/prefix peak-bridge km, bkm, loose"""
    bkm,bset,loose=net.bridges_peak_km(alive)
    # components without bridges
    adj=[[] for _ in range(net.N)]
    for ei in np.where(alive)[0]:
        if ei in bset: continue
        a,b=net.E[ei]; adj[a].append(b); adj[b].append(a)
    comp=np.full(net.N,-1,int); nc=0
    for s in range(net.N):
        if comp[s]!=-1: continue
        stack=[s]; comp[s]=nc
        while stack:
            u=stack.pop()
            for v in adj[u]:
                if comp[v]==-1: comp[v]=nc; stack.append(v)
        nc+=1
    # bridge tree adjacency
    tree=[[] for _ in range(nc)]; comp_peaks=np.zeros(nc,int)
    for i in range(net.npeaks): comp_peaks[comp[i]]+=1
    for ei in bset:
        a,b=net.E[ei]; ca,cb=comp[a],comp[b]
        tree[ca].append((cb,ei)); tree[cb].append((ca,ei))
    parent=np.full(nc,-1,int); depth=np.zeros(nc,int); prefix=np.zeros(nc)  # peak-bridge km from root
    root_of=np.arange(nc)
    for s in range(nc):
        if parent[s]!=-1: continue
        parent[s]=s; stack=[s]
        while stack:
            u=stack.pop()
            for v,ei in tree[u]:
                if parent[v]==-1:
                    parent[v]=u; depth[v]=depth[u]+1; root_of[v]=root_of[u]
                    # bridge ei separates subtree peaks (unknown here) - approximate peak-bridge if both sides have peaks:
                    # compute later via subtree peaks; store edge km in prefix temporarily as raw, fix below
                    prefix[v]=prefix[u]+net.w[ei]
                    stack.append(v)
    # subtree peak counts to know which bridges are peak-separating; recompute prefix with only those
    order=np.argsort(-depth); sub=comp_peaks.copy().astype(float)
    edge_to_parent_km=np.zeros(nc)
    # map comp->bridge ei to parent
    for ei in bset:
        a,b=net.E[ei]; ca,cb=comp[a],comp[b]
        if parent[ca]==cb: edge_to_parent_km[ca]=net.w[ei]
        elif parent[cb]==ca: edge_to_parent_km[cb]=net.w[ei]
    for u in order:
        if parent[u]!=u: sub[parent[u]]+=sub[u]
    total=net.npeaks
    # a bridge to parent is peak-separating if 0<sub[u]<total (within its tree; if tree has all peaks)
    peak_edge_km=np.where((sub>0)&(sub<total),edge_to_parent_km,0.0)
    prefix=np.zeros(nc)
    for u in np.argsort(depth):
        if parent[u]!=u: prefix[u]=prefix[parent[u]]+peak_edge_km[u]
    return comp,parent,depth,prefix,root_of,bkm

def lca_path_km(parent,depth,prefix,root_of,ca,cb):
    """vectorized: peak-bridge km on path ca-cb in bridge tree (0 if different trees)"""
    oa,ob=ca.copy(),cb.copy()
    ca=ca.copy(); cb=cb.copy(); same=root_of[ca]==root_of[cb]
    # lift deeper
    for _ in range(30):
        da,db=depth[ca],depth[cb]
        if (da==db).all(): break
        m=da>db; ca[m]=parent[ca[m]]
        m=db>da; cb[m]=parent[cb[m]]
    for _ in range(30):
        m=ca!=cb
        if not m.any(): break
        ca[m]=parent[ca[m]]; cb[m]=parent[cb[m]]
    lca=ca
    return np.where(same,prefix[oa]+prefix[ob]-2*prefix[lca],0.0)

def greedy_add(net, PT, DT, Bbridge, wp=1.0, wd=1.0, wc=1.0, gamma=1.0, max_add=1200, verbose=False, start=None):
    # start: MST over peaks (candidate edges must contain them; find indices)
    emap={(min(a,b),max(a,b)):ei for ei,(a,b) in enumerate(net.E)}
    from scipy.sparse.csgraph import minimum_spanning_tree as _mst
    M=_mst(cdist(net.V[:net.npeaks],net.V[:net.npeaks])).tocoo()
    alive=np.zeros(net.M,bool) if start is None else start.copy()
    for a,b in zip(M.row,M.col):
        ei=emap.get((min(int(a),int(b)),max(int(a),int(b))))
        if ei is not None: alive[ei]=True
    cnt=np.zeros(len(net.X),int)
    for ei in np.where(alive)[0]: cnt[net.cov[ei]]+=1
    iu=net.iu
    for step in range(max_add):
        covered=float(net.pop[cnt>0].sum())/net.totpop
        A=net.adjacency(alive)
        D=dijkstra(A,indices=list(range(net.npeaks)))  # 50 x N
        Dp=np.minimum(D[:, :net.npeaks],1e6)
        det=float(np.mean(Dp[iu]*net.inv_euclid)) if np.all(np.isfinite(Dp[iu])) else np.inf
        if np.isfinite(Bbridge):
            comp,parent,depth,prefix,root_of,bkm=bridge_tree(net,alive)
        else:
            bkm=0.0; comp=parent=depth=prefix=root_of=None
        if verbose: print(f"  add step{step} km={net.w[alive].sum():.0f} ppl={covered:.3f} det={det:.3f} bkm={bkm:.1f} E={alive.sum()}",flush=True)
        if covered>=PT and det<=DT and bkm<=Bbridge: break
        def_p=max(PT-covered,0.008); def_d=max(det-DT,0.008); def_c=max(bkm-Bbridge,1.5)
        wp_e=wp if covered<PT else 0.0; wd_e=wd if det>DT else 0.0; wc_e=wc if bkm>Bbridge else 0.0
        # coverage gain share
        gain_p=(net.cov_mat @ (net.pop*(cnt==0)))/net.totpop
        u=net.E[:,0]; v=net.E[:,1]; w=net.w
        # in-main via finite distance from peak0
        in_main=np.isfinite(D[0])
        # partial score to shortlist candidates for exact detour gain
        partial=(wp_e*gain_p/def_p)/np.power(np.maximum(w,0.05),gamma)
        partial[alive]=-np.inf
        partial[~(in_main[u]|in_main[v])]=-np.inf
        K=min(600,net.M)
        cand=np.argpartition(-partial,K-1)[:K] if K<net.M else np.arange(net.M)
        cand=cand[np.isfinite(partial[cand])]
        gain_d=np.zeros(net.M)
        if wd_e>0 and len(cand):
            Du=D[:,u[cand]]; Dv=D[:,v[cand]]; wcand=w[cand]
            inv=1.0/np.maximum(net.peak_euclid,1e-9); np.fill_diagonal(inv,0)
            gd=np.zeros(len(cand))
            for i in range(net.npeaks):
                alt=np.minimum(Du[i][None,:]+wcand[None,:]+Dv, Dv[i][None,:]+wcand[None,:]+Du)
                imp=np.maximum(Dp[i][:,None]-alt,0)*inv[i][:,None]
                gd+=imp.sum(0)
            gain_d[cand]=gd/(2*len(iu[0]))
        gain_c=np.zeros(net.M)
        if wc_e>0 and comp is not None:
            gain_c=lca_path_km(parent,depth,prefix,root_of,comp[u],comp[v])
        benefit=(wp_e*gain_p/def_p + wd_e*gain_d/def_d + wc_e*gain_c/def_c)
        score=benefit/np.power(np.maximum(w,0.05),gamma)
        score[alive]=-np.inf
        score[~(in_main[u]|in_main[v])]=-np.inf
        # edges to isolated non-peak component with no coverage gain are useless now
        ei=int(np.argmax(score))
        if not np.isfinite(score[ei]) or score[ei]<=0: break
        alive[ei]=True; cnt[net.cov[ei]]+=1
    return alive

def lattice_graph(people, peaks, h=1.5, angle=0.0, dens_thresh=120.0):
    X=np.array(people,float); P=np.array(peaks,float)
    th=np.deg2rad(angle); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    # lattice points in rotated frame covering box
    pts=[]
    rng=np.arange(-32,32+h,h)
    for a in rng:
        for b in rng:
            pts.append(R@np.array([a,b]))
    pts=np.array(pts); pts=pts[(np.abs(pts[:,0])<=30)&(np.abs(pts[:,1])<=30)]
    tree=cKDTree(X[:,:2])
    # pop within 1.6km
    idx=tree.query_ball_point(pts,1.6)
    pop_near=np.array([X[i,2].sum() if i else 0 for i in idx])
    dp=cKDTree(P).query(pts)[0]
    keep=(pop_near>dens_thresh*np.pi*1.6**2)|(dp<2.0)
    # also drop lattice pts very close to a peak (peak node serves)
    keep&=dp>0.55
    L=pts[keep]
    V=np.vstack([P,L]); npeaks=len(P)
    e=set()
    # lattice neighbor edges
    pairs=cKDTree(V).query_pairs(h*1.45)
    for a,b in pairs:
        if a>=npeaks or b>=npeaks: e.add((min(a,b),max(a,b)))
    # peak to nearby nodes
    d,idx2=cKDTree(V).query(P,k=10)
    for i in range(npeaks):
        for j,dd in zip(idx2[i],d[i]):
            if j!=i and dd<3.2: e.add((min(i,int(j)),max(i,int(j))))
    # peak-peak within 9km + peak MST
    for a,b in cKDTree(P).query_pairs(9.0): e.add((min(a,b),max(a,b)))
    Mp=minimum_spanning_tree(cdist(P,P)).tocoo()
    for a,b in zip(Mp.row,Mp.col): e.add((min(int(a),int(b)),max(int(a),int(b))))
    # each lattice node: 4 nearest regardless (connectivity for outliers near peaks)
    d,idx2=cKDTree(V).query(V,k=5)
    for i in range(len(V)):
        for j in idx2[i,1:]: e.add((min(i,int(j)),max(i,int(j))))
    return V,sorted(e)

def repair_bridges(net, alive, Bbridge, max_iter=80, verbose=False):
    alive=alive.copy()
    for it in range(max_iter):
        bkm,_,_=net.bridges_peak_km(alive)
        if verbose: print(f"  repair it{it} bkm={bkm:.1f} km={net.w[alive].sum():.0f}",flush=True)
        if bkm<=Bbridge: break
        comp,parent,depth,prefix,root_of,_=bridge_tree(net,alive)
        deg=np.zeros(net.N,int)
        for ei in np.where(alive)[0]: deg[net.E[ei,0]]+=1; deg[net.E[ei,1]]+=1
        main=np.where((deg>0)|(np.arange(net.N)<net.npeaks))[0]
        # candidate graph cost: non-alive w, alive forbidden
        cost=np.where(alive,1e6,net.w)
        A=csr_matrix((np.r_[cost,cost],(np.r_[net.E[:,0],net.E[:,1]],np.r_[net.E[:,1],net.E[:,0]])),shape=(net.N,net.N))
        D=dijkstra(A,indices=main)[:,main]
        # bridge km for all main pairs
        ca=np.repeat(comp[main],len(main)); cb=np.tile(comp[main],len(main))
        gain=lca_path_km(parent,depth,prefix,root_of,ca,cb).reshape(len(main),len(main))
        with np.errstate(divide='ignore',invalid='ignore'):
            ratio=np.where((gain>0.01)&(D<30)&(D>0.01),gain/np.maximum(D,0.2),-np.inf)
        np.fill_diagonal(ratio,-np.inf)
        ij=int(np.argmax(ratio)); i,j=divmod(ij,len(main))
        if not np.isfinite(ratio[i,j]): break
        a,b=int(main[i]),int(main[j])
        # reconstruct path a->b
        D1,pred=dijkstra(A,indices=[a],return_predecessors=True)
        emap={(min(x,y),max(x,y)):ei for ei,(x,y) in enumerate(net.E)}
        cur=b; added=0
        while cur!=a and cur>=0:
            p=pred[0,cur]
            if p<0: break
            ei=emap.get((min(p,cur),max(p,cur)))
            if ei is not None and not alive[ei]: alive[ei]=True; added+=1
            cur=p
        if added==0: break
    return alive

def _edge_cov(net, a, b):
    A,B=net.V[a],net.V[b]; w=np.hypot(*(A-B))
    tree=net.cell_tree; mid=(A+B)/2
    cand=tree.query_ball_point(mid,w/2+1.0)
    if not cand: return np.array([],int)
    cand=np.array(cand); P=net.X[cand,:2]; AB=B-A
    t=np.clip(((P-A)@AB)/max(AB@AB,1e-12),0,1)
    dist=np.hypot(*(P-(A+t[:,None]*AB)).T)
    return cand[dist<=1.0]

def relocate(net, alive, PT, DT, Bbridge, rounds=3, lam_p=700.0, verbose=False):
    alive=alive.copy()
    # incident candidate edges per node
    inc=[[] for _ in range(net.N)]
    for ei,(a,b) in enumerate(net.E): inc[a].append(ei); inc[b].append(ei)
    def state():
        cnt=np.zeros(len(net.X),int)
        for ei in np.where(alive)[0]: cnt[net.cov[ei]]+=1
        return cnt
    for rnd in range(rounds):
        improved=0
        cnt=state(); covered=float(net.pop[cnt>0].sum())
        bkm,bset,loose=net.bridges_peak_km(alive)
        length=float(net.w[alive].sum())
        deg=np.zeros(net.N,int)
        for ei in np.where(alive)[0]: deg[net.E[ei,0]]+=1; deg[net.E[ei,1]]+=1
        nodes=[i for i in range(net.npeaks,net.N) if deg[i]>=2]
        for node in nodes:
            nbrs=[net.E[ei,1] if net.E[ei,0]==node else net.E[ei,0] for ei in inc[node] if alive[ei]]
            if len(nbrs)<2: continue
            cur=net.V[node].copy()
            proposals=[]
            proposals.append(net.V[nbrs].mean(0))
            # pop-weighted centroid of cells within 1.3km + neighbors
            d=np.hypot(*(net.X[:,:2]-cur).T); m=d<1.3
            if m.sum()>3:
                wts=net.X[m,2]
                proposals.append((net.X[m,:2]*wts[:,None]).sum(0)/wts.sum())
                proposals.append(0.5*net.V[nbrs].mean(0)+0.5*(net.X[m,:2]*wts[:,None]).sum(0)/wts.sum())
            for dx,dy in ((0.4,0),(-0.4,0),(0,0.4),(0,-0.4),(0.3,0.3),(-0.3,0.3),(0.3,-0.3),(-0.3,-0.3)):
                proposals.append(cur+np.array([dx,dy]))
            best=None
            alive_inc=[ei for ei in inc[node] if alive[ei]]
            base_len_inc=sum(net.w[ei] for ei in alive_inc)
            # coverage counts without incident edges
            cnt_wo=cnt.copy()
            for ei in alive_inc: cnt_wo[net.cov[ei]]-=1
            base_cov_wo=float(net.pop[cnt_wo>0].sum())
            for prop in proposals:
                if np.hypot(*(prop-cur))<0.05 or np.abs(prop).max()>30: continue
                # tentative move
                oldV=net.V[node].copy(); net.V[node]=prop
                new_len_inc=0.0; new_covs={}
                for ei in alive_inc:
                    a,b=net.E[ei]; new_len_inc+=np.hypot(*(net.V[a]-net.V[b]))
                    new_covs[ei]=_edge_cov(net,a,b)
                cnt_new=cnt_wo.copy()
                for ei in alive_inc: cnt_new[new_covs[ei]]+=1
                covered_new=float(net.pop[cnt_new>0].sum())
                net.V[node]=oldV
                if covered_new < PT*net.totpop: continue
                dlen=new_len_inc-base_len_inc
                dpeople=(covered_new-covered)/net.totpop
                score=dlen-lam_p*dpeople
                if score<-0.02 and (best is None or score<best[0]):
                    best=(score,prop.copy(),dlen,covered_new,new_covs)
            if best is None: continue
            # apply tentatively, check detour + bridges exact; revert if fail
            score,prop,dlen,covered_new,new_covs=best
            saved={ei:(net.w[ei],net.cov[ei]) for ei in inc[node]}
            oldV=net.V[node].copy(); net.V[node]=prop
            for ei in inc[node]:
                a,b=net.E[ei]; net.w[ei]=np.hypot(*(net.V[a]-net.V[b])); net.cov[ei]=_edge_cov(net,a,b)
            bkm_new,_,loose_new=net.bridges_peak_km(alive)
            det_new=net.detour(alive)
            if bkm_new<=Bbridge+1e-9 and det_new<=DT and loose_new<1e-9:
                cnt=state(); covered=float(net.pop[cnt>0].sum()); length=float(net.w[alive].sum()); improved+=1
            else:
                net.V[node]=oldV
                for ei,(w,c) in saved.items(): net.w[ei]=w; net.cov[ei]=c
        if verbose: print(f"  relocate round{rnd} improved={improved} km={net.w[alive].sum():.1f} ppl={net.people_share(alive):.3f}",flush=True)
        if improved==0: break
    rows=[];cols=[]
    for ei,c in enumerate(net.cov): rows+=[ei]*len(c); cols+=list(c)
    net.cov_mat=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(net.M,len(net.X)))
    return alive

def insert_reprune(net, alive, PT, DT, Bbridge, rounds=4, seed=0, verbose=False, topk=50, randk=40):
    rng=np.random.default_rng(seed)
    best=alive.copy(); best_km=float(net.w[best].sum())
    for rnd in range(rounds):
        cnt=np.zeros(len(net.X),int)
        for ei in np.where(best)[0]: cnt[net.cov[ei]]+=1
        gain_p=(net.cov_mat@(net.pop*(cnt==0)))/net.totpop
        # shortcut value: graph distance between endpoints vs w
        A=net.adjacency(best)
        deg=np.zeros(net.N,int)
        for ei in np.where(best)[0]: deg[net.E[ei,0]]+=1; deg[net.E[ei,1]]+=1
        main=np.where(deg>0)[0]
        D=dijkstra(A,indices=main)
        pos={n:i for i,n in enumerate(main)}
        u,v=net.E[:,0],net.E[:,1]
        gd=np.zeros(net.M)
        mu=np.array([pos.get(x,-1) for x in u]); mv=np.array([pos.get(x,-1) for x in v])
        ok=(mu>=0)&(mv>=0)
        gd[ok]=np.maximum(D[mu[ok],v[ok]]-net.w[ok],0)
        score=(gain_p*900+gd*2.0)/np.maximum(net.w,0.05)
        score[best]=-np.inf
        # only edges touching main component (or both endpoints near main)
        score[~((deg[u]>0)|(deg[v]>0))]=-np.inf
        top=np.argsort(-score)[:topk]
        rand=rng.choice(np.where(~best)[0],size=min(randk,(~best).sum()),replace=False) if randk else np.array([],int)
        trial=best.copy(); trial[top]=True; trial[rand]=True
        trial=greedy_delete2(net,PT,DT,Bbridge,start=trial)
        m=net.metrics(trial)
        if verbose: print(f"  insert round{rnd} km={m['km']:.1f} best={best_km:.1f} ppl={m['people']:.3f} det={m['detour']:.3f} bkm={m['bridge_km']:.1f}",flush=True)
        if m['km']<best_km-0.5 and m['people']>=PT and m['detour']<=DT and m['bridge_km']<=Bbridge+1e-9:
            best=trial; best_km=m['km']
    return best

def lns(net, alive, PT, DT, Bbridge, rounds=6, seed=1, verbose=False):
    rng=np.random.default_rng(seed)
    best=alive.copy(); best_km=float(net.w[best].sum())
    # snapshot node positions (relocate mutates net.V); restore best at end via stored copy
    best_V=net.V.copy(); best_w=net.w.copy(); best_cov=list(net.cov)
    for rnd in range(rounds):
        trial=best.copy()
        idx=np.where(trial)[0]
        frac=rng.uniform(0.04,0.12)
        drop=rng.choice(idx,size=max(3,int(frac*len(idx))),replace=False)
        trial[drop]=False
        # reconnect peaks if needed via greedy_add start (MST edges re-added there)
        trial=greedy_add(net,PT,DT,float('inf'),wp=float(rng.uniform(0.7,2.0)),wd=float(rng.uniform(0.5,1.5)),gamma=float(rng.uniform(0.85,1.05)),start=trial)
        trial=repair_bridges(net,trial,Bbridge)
        trial=greedy_delete2(net,PT,DT,Bbridge,start=trial)
        trial=relocate(net,trial,PT,DT,Bbridge,rounds=2,lam_p=float(rng.uniform(400,1100)))
        trial=greedy_delete2(net,PT,DT,Bbridge,start=trial)
        m=net.metrics(trial)
        feas=m['people']>=PT-1e-9 and m['detour']<=DT+1e-9 and m['bridge_km']<=Bbridge+1e-9 and m['loose_km']<1e-9
        if verbose: print(f"  lns{rnd} km={m['km']:.1f} best={best_km:.1f} feas={feas}",flush=True)
        if feas and m['km']<best_km-0.3:
            best=trial; best_km=m['km']; best_V=net.V.copy(); best_w=net.w.copy(); best_cov=list(net.cov)
        else:
            # restore geometry of best
            net.V[:]=best_V; net.w[:]=best_w; net.cov=list(best_cov)
            rows=[];cols=[]
            for ei,c in enumerate(net.cov): rows+=[ei]*len(c); cols+=list(c)
            net.cov_mat=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(net.M,len(net.X)))
    return best

# ---------------- entry ----------------
import json as _json, sys as _sys, math as _math

def _targets(people):
    X=np.array(people,float); tot=X[:,2].sum()
    dens3=float(X[X[:,2]>3000,2].sum()/tot) if tot>0 else 0.0
    s=dens3+0.08*_math.log10(max(tot,1.0)/3e6)
    PT=min(0.76,max(0.64,0.54+0.32*s))
    DT=min(1.45,max(1.35,1.53-0.20*s))
    B=min(10.0,max(6.0,13.0-8.0*s))
    return PT,DT,B

_MEMBERS=[(1.6,0,1,1,1),(1.6,27,1,1,1),(1.35,12,1.4,0.7,0.9),(1.9,0,0.8,1.3,1),
          (1.6,45,2,0.6,0.85),(1.45,60,1.2,0.8,0.95),(1.75,18,0.7,1.4,1),(1.3,38,1.8,0.5,0.8),
          (1.6,15,1,1,1),(1.45,0,1,1,1),(1.75,45,1,1,1),(1.35,45,1.2,0.8,0.9),
          (1.9,27,1.4,0.7,0.9),(1.25,0,1.4,0.7,0.9),(1.25,30,1,1,1),(2.05,12,0.8,1.3,1),
          (1.6,0,2.5,0.4,0.8),(1.6,0,0.6,1.6,1.05),(1.45,22,1.8,0.5,0.85),(1.75,60,1.2,0.8,0.95),
          (1.35,0,1,1,1),(1.9,45,2,0.6,0.85),(1.5,8,1.1,0.9,0.95),(1.65,33,0.9,1.1,1)]

def _pipeline(net,PT,DT,B,wp,wd,gam):
    alive=greedy_add(net,PT,DT,float('inf'),wp=wp,wd=wd,gamma=gam)
    alive=repair_bridges(net,alive,B)
    alive=greedy_delete2(net,PT,DT,B,start=alive)
    alive=relocate(net,alive,PT,DT,B,rounds=2)
    alive=greedy_delete2(net,PT,DT,B,start=alive)
    return alive

def solve(city):
    people,peaks=city["people"],city["peaks"]
    PT,DT,B=_targets(people)
    # deterministic work sizing by input size
    members=_MEMBERS
    lns_rounds=24
    best=None; fallback=None
    for (h,ang,wp,wd,gam) in members:
        V,E=lattice_graph(people,peaks,h=h,angle=ang)
        net=Net(V,E,people,len(peaks))
        alive=_pipeline(net,PT,DT,B,wp,wd,gam)
        m=net.metrics(alive)
        feas=(m['people']>=PT-1e-9 and m['detour']<=DT+1e-9 and m['bridge_km']<=B+1e-9 and m['loose_km']<1e-9)
        obj=m['km']+500.0*max(0.0,m['bridge_km']/max(m['km'],1.0)-0.02)
        if feas and (best is None or obj<best[0]):
            best=(obj,net,alive.copy())
        viol=(max(0.0,PT-m['people'])*2000+max(0.0,m['detour']-DT)*2000
              +max(0.0,m['bridge_km']-B)*10+m['km']*0.01)
        if fallback is None or viol<fallback[0]:
            fallback=(viol,net,alive.copy())
    if best is None:
        # relax bridge budget and retry repair/prune on the least-violating member
        _,net,alive=fallback
        alive=repair_bridges(net,alive,B*2.0)
        alive=greedy_add(net,PT,DT,float('inf'),start=alive)
        alive=repair_bridges(net,alive,B*2.0)
        alive=greedy_delete2(net,PT,DT,B*2.0,start=alive)
        best=(net.metrics(alive)['km'],net,alive)
    else:
        _,net,alive=best
        alive=lns(net,alive,PT,DT,B,rounds=lns_rounds)
        alive=insert_reprune(net,alive,PT,DT,B,rounds=4)
        alive=relocate(net,alive,PT,DT,B,rounds=2)
        alive=greedy_delete2(net,PT,DT,B,start=alive)
    # emit only active nodes + peaks, remapped; peaks first in original order
    idx=np.where(alive)[0]
    used=sorted(set([int(net.E[i,0]) for i in idx]+[int(net.E[i,1]) for i in idx]+list(range(len(peaks)))))
    remap={old:new for new,old in enumerate(used)}
    nodes=[[float(min(30.0,max(-30.0,net.V[i,0]))),float(min(30.0,max(-30.0,net.V[i,1])))] for i in used]
    # peak nodes exactly at peak coordinates
    for i,p in enumerate(peaks):
        nodes[remap[i]]=[float(p[0]),float(p[1])]
    links=[[remap[int(net.E[i,0])],remap[int(net.E[i,1])]] for i in idx]
    links=[l for l in links if l[0]!=l[1]]
    return {"nodes":nodes,"links":links,"peaks":[remap[i] for i in range(len(peaks))]}

if __name__=="__main__":
    city=_json.load(open(_sys.argv[1]))
    net=solve(city)
    _json.dump(net,open(_sys.argv[2],"w"))
