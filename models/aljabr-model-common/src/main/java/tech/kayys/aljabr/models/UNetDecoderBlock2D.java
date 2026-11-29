package tech.kayys.aljabr.models;
import java.util.ArrayList; import java.util.LinkedHashMap; import java.util.List; import java.util.Map; import java.util.Objects;
import tech.kayys.aljabr.core.backend.ComputeBackend; import tech.kayys.aljabr.core.nn.NNModule; import tech.kayys.aljabr.core.nn.Upsample2d; import tech.kayys.aljabr.core.tensor.Tensor; import tech.kayys.aljabr.core.tensor.TensorOps;
/** Decoder stage that fuses a skip then applies configurable residual and attention policies. */
public final class UNetDecoderBlock2D extends NNModule {
    private final Upsample2d upsample; private final List<ResnetBlock2D> residualBlocks; private final Map<Integer,SpatialTransformer> attentions;
    public UNetDecoderBlock2D(ComputeBackend b,int hidden,int skip,int out,int time,Integer heads,int headDim,int context){this(b,hidden,skip,out,time,heads,headDim,context,2);}
    public UNetDecoderBlock2D(ComputeBackend b,int hidden,int skip,int out,int time,Integer heads,int headDim,int context,int count){this(b,hidden,skip,out,time,heads==null?UNetAttentionConfig.disabled():UNetAttentionConfig.afterEachResidual(heads),headDim,context,count);}
    public UNetDecoderBlock2D(ComputeBackend backend,int hiddenChannels,int skipChannels,int outChannels,int timeEmbeddingDim,UNetAttentionConfig attention,int attentionHeadDim,int contextDim,int count){
        super(backend); Objects.requireNonNull(attention,"attention config must not be null"); if(count<=0) throw new IllegalArgumentException("residualBlockCount must be positive");
        if(attention.enabled() && outChannels%attention.heads()!=0) throw new IllegalArgumentException("outChannels must be divisible by attention heads");
        upsample=register("upsample",new Upsample2d(backend,2.0f)); List<ResnetBlock2D> blocks=new ArrayList<>(count); Map<Integer,SpatialTransformer> attentionBlocks=new LinkedHashMap<>();
        for(int i=0;i<count;i++){int input=i==0?Math.addExact(hiddenChannels,skipChannels):outChannels; blocks.add(register(i==0?"resnet_in":"resnet_"+i,new ResnetBlock2D(backend,input,outChannels,timeEmbeddingDim)));
            if(attention.appliesAfter(i,count)) attentionBlocks.put(i,register(i==0?"attention":"attention_"+i,new SpatialTransformer(backend,outChannels,attention.heads(),attentionHeadDim,contextDim)));}
        residualBlocks=List.copyOf(blocks); attentions=Map.copyOf(attentionBlocks);
    }
    @Override public Tensor forward(Tensor input){throw new UnsupportedOperationException("UNetDecoderBlock2D requires an encoder skip tensor and optional conditioning");}
    public Tensor forward(Tensor input,Tensor skip,Tensor timeEmbedding,Tensor context){Objects.requireNonNull(input,"input must not be null");Objects.requireNonNull(skip,"skip must not be null");
        if(input.shape().rank()!=4||skip.shape().rank()!=4||input.shape().dim(0)!=skip.shape().dim(0)) throw new IllegalArgumentException("decoder input and skip must be rank-4 tensors with matching batches");
        Tensor resized=upsample.forwardTo(input,skip); Tensor hidden=TensorOps.cat(List.of(resized,skip),1);
        for(int i=0;i<residualBlocks.size();i++){hidden=residualBlocks.get(i).forward(hidden,timeEmbedding);SpatialTransformer a=attentions.get(i);if(a!=null)hidden=a.forward(hidden,context);} return hidden;}
    public int residualBlockCount(){return residualBlocks.size();} public boolean hasAttention(){return !attentions.isEmpty();} public int attentionBlockCount(){return attentions.size();}
}