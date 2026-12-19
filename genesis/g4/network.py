"""CPU inference for the quantized Genesis policy and multi-horizon value network."""
# Appended to the frozen V2 source with the shared imports and circular padding.

def _g4_unpack(raw):
    data=lzma.decompress(raw)
    offset=int.from_bytes(data[:4],'little')+4
    tensors={}
    for name,shape,small in json.loads(data[4:offset]):
        count=math.prod(shape)
        if small:
            x=np.frombuffer(data,np.float16,count,offset).astype(np.float32)
            offset+=count*2
        else:
            scale=np.frombuffer(data,np.float16,shape[0],offset).astype(np.float32)
            offset+=2*shape[0]
            codes=np.frombuffer(data,np.int8,count,offset).reshape(shape[0],-1)
            x=codes*scale[:,None]
            offset+=count
        w=torch.from_numpy(x.reshape(shape))
        tensors[name]=w.contiguous(memory_format=torch.channels_last) if w.ndim==4 else w
    assert offset==len(data)
    return tensors


class _G4Network:
    def __init__(self,raw):
        w=_g4_unpack(raw)
        self.w=w
        # Fold evaluation-mode batch normalization into each convolution.
        def folded(prefix):
            inv=w[prefix+'.1.weight']*torch.rsqrt(w[prefix+'.1.running_var']+1e-5)
            return (w[prefix+'.0.weight']*inv[:,None,None,None],
                    w[prefix+'.1.bias']-inv*w[prefix+'.1.running_mean'])
        self.stem=folded('start')
        self.layers=[folded('layers.'+str(i)) for i in range(12)]
        self.context=[w['context.%d.weight'%i] for i in range(6)]

    @torch.inference_mode()
    def forward_batch(self,x):
        w=self.w
        a=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)).contiguous(memory_format=torch.channels_last)
        a=F.relu(F.conv2d(a,*self.stem))
        for i,(weight,bias) in enumerate(self.layers):
            if not i%2:
                residual=a
            a=F.conv2d(_circ_pad(a),weight,bias)
            if i%2:
                pooled=F.linear(a.mean((2,3)),self.context[i//2])
                a=residual+a+pooled[:,:,None,None]
            a=F.relu(a)
        pi=F.conv2d(a,w['pi.weight'],w['pi.bias']).reshape(len(x),8,N).numpy()
        vf=torch.cat((a.mean((2,3)),a.amax((2,3))),dim=1)
        hidden=F.relu(F.linear(vf,w['v.0.weight'],w['v.0.bias']))
        val=F.linear(hidden,w['v.2.weight'],w['v.2.bias']).numpy()
        return pi[:,:5],pi[:,5:],val
