package tech.kayys.aljabr.models;
import java.util.ArrayList; import java.util.LinkedHashMap; import java.util.List; import java.util.Map; import java.util.Objects;
import tech.kayys.aljabr.core.backend.ComputeBackend; import tech.kayys.aljabr.core.nn.NNModule; import tech.kayys.aljabr.core.tensor.Tensor;
/** Encoder stage with configurable residual depth and attention placement. */
public final class UNetEncoderBlock2D extends NNModule {
    private final List<ResnetBlock2D> residualBlocks; private final Map<Integer, SpatialTransformer> attentions;
    public UNetEncoderBlock2D(ComputeBackend b,int in,int out,int time,Integer heads,int headDim,int context) { this(b,in,out,time,heads,headDim,context,1); }
    public UNetEncoderBlock2D(ComputeBackend b,int in,int out,int time,Integer heads,int headDim,int context,int count) { this(b,in,out,time,heads==null?UNetAttentionConfig.disabled():UNetAttentionConfig.afterEachResidual(heads),headDim,context,count); }
    public UNetEncoderBlock2D(ComputeBackend backend,int inChannels,int outChannels,int timeEmbeddingDim,UNetAttentionConfig attention,int attentionHeadDim,int contextDim,int count) {
        super(backend); Objects.requireNonNull(attention,"attention config must not be null");
        if(count<=0) throw new IllegalArgumentException("residualBlockCount must be positive");
        if(attention.enabled() && outChannels%attention.heads()!=0) throw new IllegalArgumentException("outChannels must be divisible by attention heads");
        List<ResnetBlock2D> blocks=new ArrayList<>(count); Map<Integer,SpatialTransformer> attentionBlocks=new LinkedHashMap<>(); int current=inChannels;
        for(int i=0;i<count;i++){ blocks.add(register(i==0?"resnet":"resnet_"+i,new ResnetBlock2D(backend,current,outChannels,timeEmbeddingDim))); current=outChannels;
            if(attention.appliesAfter(i,count)) attentionBlocks.put(i,register(i==0?"attention":"attention_"+i,new SpatialTransformer(backend,outChannels,attention.heads(),attentionHeadDim,contextDim))); }
        residualBlocks=List.copyOf(blocks); attentions=Map.copyOf(attentionBlocks);
    }
    @Override public Tensor forward(Tensor input){return forward(input,null,null);}
    public Tensor forward(Tensor input,Tensor timeEmbedding,Tensor context){ Objects.requireNonNull(input,"input must not be null"); Tensor hidden=input;
        for(int i=0;i<residualBlocks.size();i++){ hidden=residualBlocks.get(i).forward(hidden,timeEmbedding); SpatialTransformer a=attentions.get(i); if(a!=null) hidden=a.forward(hidden,context); } return hidden; }
    public int residualBlockCount(){return residualBlocks.size();} public boolean hasAttention(){return !attentions.isEmpty();} public int attentionBlockCount(){return attentions.size();}
}