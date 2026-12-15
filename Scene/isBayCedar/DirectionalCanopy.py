"""Optional directional extension to the 1D Bay Cedar joint fitter.

Q is stored internally as ell_min^2 Q. Symmetric packed order is xx yy zz xy xz yz.
The shader interpolates this tensor, projects along the ray, then decodes ell.
"""
import math

import numpy as np
import torch as t

from FitJointNormal import JointCanopy, DEVICE, hermite, jet, crossing


def quadratic(d):
    x,y,z = d.unbind(1)
    return t.stack((x*x,y*y,z*z,2*x*y,2*x*z,2*y*z),dim=1)


def multiply(q, v):
    xx,yy,zz,xy,xz,yz = q.unbind(1)
    x,y,z = v.unbind(1)
    return t.stack((xx*x+xy*y+xz*z,xy*x+yy*y+yz*z,xz*x+yz*y+zz*z),dim=1)


class DirectionalCanopy(JointCanopy):
    def __init__(self, base, max_ell=.55, kernel_pair=False):
        super().__init__(base)
        if not .55 <= max_ell <= 2.:
            raise ValueError('Choose a principal length cap in [0.55, 2] voxel widths')
        self.max_ell = max_ell
        self.kernels = 2 if kernel_pair else 1
        self.lower = (.32/max_ell)**2
        self.identity = t.tensor([1.,1.,1.,0.,0.,0.],device=DEVICE)[:,None]
        self.matrices = t.tensor([[0,3,4],[3,1,5],[4,5,2]],device=DEVICE)
        # Both the air and wood have isotropic kernels. Keep them fixed.
        ell = np.fromfile(base/'ell.f32',dtype='<f4').reshape(self.shape)
        q0 = (.32*self.s0/.24/t.from_numpy(ell).to(DEVICE)).square()
        tensors = self.identity.view(1,6,1,1,1)*q0
        self.vol = t.cat([self.vol.detach()]+[tensors]*self.kernels,dim=1).requires_grad_()
        self.init_filters()

    def init_filters(self):
        # Precompute filters, not fields. Each position mixes two adjacent
        # filters applied to the SAME 1D coefficients, with unit L2 norm.
        # Preserve the old seven filters and extend only the broad end. Keep
        # adjacent precision ratios small even at the longest length.
        old = (.32/.55)**2
        q = t.linspace(old,1.,7,device=DEVICE)
        self.scale = 6/(1-old)
        self.extra = math.ceil(math.log(old/self.lower)/math.log(1.22))
        if self.extra:
            ext = t.linspace(math.log(self.lower),math.log(old),self.extra+1,device=DEVICE)
            q = t.cat((ext[:-1].exp(),q))
        self.nodes = q
        self.bins = len(q)-1
        # Full support for any point on the [-4h,4h] chord, including both ends.
        radius = math.ceil((4.+3.*self.max_ell)/self.spacing)
        self.lattice = t.arange(-radius,radius+1,device=DEVICE)*self.spacing
        ell = self.ell*q.rsqrt()
        x = (self.t[:,None,None]-self.lattice[None,None,:])/ell[None,:,None]
        v = ((3.-x.abs())*2.).clamp(0,1)
        w = (-x.square()).exp()*v.square()*(3-2*v)
        dw = (-2*x*w-12*x.sign()*v*(1-v)*(-x.square()).exp())/ell[None,:,None]
        norm = w.norm(dim=2,keepdim=True)
        w = w/norm
        dw = (dw-(dw*w).sum(2,keepdim=True)*w)/norm
        self.bq = w.sum(2)/math.sqrt(len(self.lattice))
        self.dbq = dw.sum(2)/math.sqrt(len(self.lattice))
        self.Pq = (w-w.mean(2,keepdim=True)).flatten(0,1).T.contiguous()
        self.Dq = (dw-dw.mean(2,keepdim=True)).flatten(0,1).T.contiguous()
        self.rho = (w[:,:-1]*w[:,1:]).sum(2)
        self.drho = (dw[:,:-1]*w[:,1:]+w[:,:-1]*dw[:,1:]).sum(2)

    def warm_start(self,folder):
        base = super().warm_start(folder)
        values = [base]
        for k in range(self.kernels):
            path = folder/('precision2.f32' if k else 'precision.f32')
            if path.exists():
                data = np.memmap(path,mode='r',dtype='<f4').reshape(-1,6)[self.index].T
                rel = t.as_tensor(data,device=DEVICE)*self.ell**2-self.identity
            else:
                # A single kernel has an equivalent representation with two
                # independent, identical covariance functions of half variance.
                rel = values[-1] if k else base.new_zeros(6,self.count)
            values.append(rel)
        return t.cat(values)

    def params(self,update):
        return t.cat((super().params(update),self.identity.repeat(self.kernels,1)+update[2:]))

    @t.no_grad()
    def write(self,params):
        self.vol.view(2+6*self.kernels,-1)[:,self.active] = params

    @t.no_grad()
    def project(self,residual):
        # Projection to a spectral box preserves positive definiteness and
        # fixes the global spacing, without differentiating eigenvectors.
        for block in residual[2:].split(6):
            self.project_block(block)

    def project_block(self,block):
        matrix = block.T[:,self.matrices]
        w,v = np.linalg.eigh(matrix.cpu().numpy())
        w = w.clip(self.lower-1.,0.)
        m = (v*w[:,None,:]) @ v.transpose(0,2,1)
        packed = m[:,[0,1,2,0,0,1],[0,1,2,1,2,2]]
        block.copy_(t.from_numpy(packed.T))

    def export(self,folder,update):
        super().export(folder,update)
        self.write(self.params(update))
        for k,block in enumerate(update[2:].split(6)):
            a = self.vol.detach()[0,2+6*k:8+6*k].movedim(0,-1).cpu().numpy()/self.ell**2
            a.tofile(folder/('precision2.f32' if k else 'precision.f32'))
            eig = np.linalg.eigvalsh(block.T[:,self.matrices].cpu().numpy())+1
            print('Principal length medians (h)', np.median(self.ell/np.sqrt(eig),axis=0),flush=True)

    def filtered_noise(self,q,xi,pairs):
        if self.extra:
            q = q.clamp(self.lower,1.)
            index = t.bucketize(q,self.nodes[1:-1],right=True)
            local_scale = (self.nodes[index+1]-self.nodes[index]).reciprocal()
            f = (q-self.nodes[index])*local_scale
        else:
            pos = ((q-self.lower)*self.scale).clamp(0,self.bins)
            index = pos.long().clamp_max(self.bins-1)
            f = pos-index
        j = t.arange(len(self.t),device=DEVICE)
        rho = self.rho[j,index]
        inv = (1.-2*f*(1-f)*(1-rho)).rsqrt()
        w0,w1 = (1-f)*inv,f*inv
        b = w0*self.bq[j,index]+w1*self.bq[j,index+1]
        bank = (xi @ self.Pq).view(len(q),pairs,len(j),self.bins+1)
        idx = index[:,None,:,None].expand(-1,pairs,-1,-1)
        z = (w0[:,None]*bank.gather(3,idx).squeeze(3)
             +w1[:,None]*bank.gather(3,idx+1).squeeze(3))
        def endpoints(k,j,Z):
            # Interpolate the time derivatives and differentiate the normalized
            # blend w.r.t. projected precision. Include both in endpoint slopes.
            size = len(xi)
            owner = (k % size)//pairs
            sign = t.where(k<size,1.,-1.)
            dbank = (xi @ self.Dq).view(size,len(self.t),self.bins+1)
            vbank = bank.flatten(0,1)
            def endpoint(i):
                low = index[owner,i]
                blend = f[owner,i]
                r = inv[owner,i]
                def column(a):
                    return (sign*vbank[k%size,i,a]+Z*self.bq[i,a],
                            sign*dbank[k%size,i,a]+Z*self.dbq[i,a])
                a,da = column(low)
                c,dc = column(low+1)
                value = r*t.lerp(a,c,blend)
                slope = r*t.lerp(da,dc,blend)-value*r.square()*blend*(1-blend)*self.drho[i,low]
                scale = local_scale[owner,i] if self.extra else self.scale
                dq = scale*(r*(c-a)+value*r.square()*(1-2*blend)*(1-rho[owner,i]))
                return value,slope,dq
            return endpoint(j),endpoint(j+1)
        return b,z,endpoints

    def thresholds(self,rays,pairs,rng,return_jet=False):
        par = self.interpolate(self.vol,self.coords(rays))
        m,s = par[:2]
        coeff = quadratic(rays[:,3:6]).T[:,:,None]
        q = [(p*coeff).sum(0) for p in par[2:].split(6)]
        xi = t.randn(len(rays)*pairs,len(self.lattice),device=DEVICE,generator=rng)
        if self.kernels == 1:
            b,z,endpoint = self.filtered_noise(q[0],xi,pairs)
        else:
            # Rotate two independent standard vectors into common and
            # difference coordinates. Only Z = <xi,e> is integrated out.
            # The entire difference vector, including <eta,e>, is retained.
            # At Q1=Q2 this reduces to the original common realization.
            eta = t.randn(xi.shape,device=DEVICE,generator=rng)
            offset = eta.sum(1)/math.sqrt(len(self.lattice))
            a,u,first = self.filtered_noise(q[0],xi+eta,pairs)
            c,v,second = self.filtered_noise(q[1],xi-eta,pairs)
            b = .5*(a+c)
            z = .5*(u+v+(a-c)[:,None]*offset.view(len(rays),pairs,1))
        ratio = (m/s.clamp_min(1.e-4))[:,None]
        x = t.cat(((ratio+z)/b[:,None],(ratio-z)/b[:,None])).flatten(0,1)

        def reconstruct(k,j,Z,noise3):
            owner = (k%len(xi))//pairs
            if self.kernels==1:
                left,right = endpoint(k,j,Z)
            else:
                delta = t.where(k<len(xi),1.,-1.)*offset[k%len(xi)]
                l1,r1 = first(k,j,Z+delta)
                l2,r2 = second(k,j,Z-delta)
                def combine(a,b):
                    return (.5*(a[0]+b[0]),.5*(a[1]+b[1]),.5*a[2],.5*b[2])
                left,right = combine(l1,l2),combine(r1,r2)
            return self.directional_normals(rays[owner],j,left,right,noise3,return_jet)
        return x,reconstruct

    def sample(self,rays,pairs,rng):
        x,_ = self.thresholds(rays,pairs,rng)
        a,b = x[:,:51].min(1).values,x[:,50:].min(1).values
        pred = t.special.ndtr(t.stack((a,b,t.minimum(a,b)),dim=1))
        target = 1.-rays[:,6:8]
        return pred.view(2,len(rays),pairs,3).mean(0), t.cat((target,target.prod(1,keepdim=True)),dim=1)

    def directional_normals(self,r,j,left,right,noise3,return_jet=False):
        d = r[:,3:6]
        coeff = quadratic(d)
        p = r[:,:3]+self.t[j,None]*d
        l,h = self.spatial(t.cat((p,p+self.dt*d))).chunk(2)
        def parameter_gradient(v,derivatives):
            # Do not average Q before evaluating the two noise functions.
            # The individual positional responses multiply their own grad q.
            return sum(dq[:,None]*(block[:,:,1:]*coeff[:,:,None]).sum(1)
                       for dq,block in zip(derivatives,v[:,2:].split(6,dim=1)))
        def endpoint(v,noise):
            z,dz = noise[:2]
            m,s = v[:,0],v[:,1]
            dz = dz+(parameter_gradient(v,noise[2:])*d).sum(1)
            a = ((m[:,1:]+z[:,None]*s[:,1:])*d).sum(1)+s[:,0]*dz
            return m[:,0]+s[:,0]*z,self.dt*a,self.dt*dz
        y0,a0,b0 = endpoint(l,left)
        y1,a1,b1 = endpoint(h,right)
        poly = hermite(y0,y1,a0,a1)
        u = crossing(poly)
        axial = jet(poly,u)[1]/self.dt
        z = jet(hermite(left[0],right[0],b0,b1),u)[0]
        dzdq = [t.lerp(a,b,u) for a,b in zip(left[2:],right[2:])]
        hit = p+self.dt*u[:,None]*d
        v = self.spatial(hit)
        m,s = v[:,0],v[:,1]
        g = m[:,1:]+z[:,None]*s[:,1:]+s[:,:1]*parameter_gradient(v,dzdq)
        # Condition a draw with covariance sigma^2 Q on the same axial slope.
        # Cholesky + projection is equivalent in law to the shader's 2D draw.
        q = v[:,2:,0].reshape(len(v),self.kernels,6).mean(1)
        qd = multiply(q,d)
        gain = qd/(qd*d).sum(1,keepdim=True)
        xx,yy,zz,xy,xz,yz = q.unbind(1)
        a = xx.sqrt()
        b,c = xy/a,xz/a
        e = (yy-b*b).sqrt()
        f = (yz-b*c)/e
        h = (zz-c*c-f*f).sqrt()
        x,y,z = noise3.unbind(1)
        noise = t.stack((a*x,b*x+e*y,c*x+f*y+h*z),dim=1)
        if return_jet:
            # Use the same root, derivative and conditional draw for all
            # transverse ablations. Convert the normalized gradients to world units.
            drift = .24*g
            center = g + (axial-(g*d).sum(1))[:,None]*gain
        g = g + (s[:,:1]/self.ell)*noise
        g = g + (axial-(g*d).sum(1))[:,None]*gain
        if return_jet:
            trace = (.24*s[:,0]/self.ell).square()*(xx+yy+zz)
            return hit,d,.24*axial,.24*center,.24*g,gain,trace,drift
        return self.orient(g,d)
