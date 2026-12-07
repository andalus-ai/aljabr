package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.spi.model.ir.*;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.*;

/** Metadata-first ONNX ModelProto reader. Raw tensor payloads remain lazy file ranges. */
public final class OnnxModelDescriptorReader implements ModelDescriptorReader {
    @Override public Set<String> formats() { return Set.of("ONNX"); }

    @Override public ModelDescriptor read(Path source) throws IOException {
        Path file = source.toAbsolutePath().normalize();
        if (!Files.isRegularFile(file)) throw new IOException("ONNX source is not a regular file: " + file);
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
            WireReader root = new WireReader(channel, 0, channel.size());
            String producer = "", producerVersion = "", domain = "", doc = "";
            long irVersion = 0, modelVersion = 0;
            GraphData graph = null;
            Map<String,String> metadata = new LinkedHashMap<>();
            List<String> opsets = new ArrayList<>();
            while (root.hasRemaining()) {
                int tag = root.tag();
                switch (tag >>> 3) {
                    case 1 -> irVersion = root.varint();
                    case 2 -> producer = root.string();
                    case 3 -> producerVersion = root.string();
                    case 4 -> domain = root.string();
                    case 5 -> modelVersion = root.varint();
                    case 6 -> doc = root.string();
                    case 7 -> graph = parseGraph(root.message(), file);
                    case 8 -> opsets.add(parseOpset(root.message()));
                    case 14 -> { Map.Entry<String,String> e = parseStringEntry(root.message()); metadata.put(e.getKey(), e.getValue()); }
                    default -> root.skip(tag & 7);
                }
            }
            if (graph == null) throw new IOException("ONNX ModelProto does not contain a graph");
            metadata.put("onnx.ir_version", Long.toString(irVersion));
            metadata.put("onnx.model_version", Long.toString(modelVersion));
            metadata.put("onnx.producer_name", producer);
            metadata.put("onnx.producer_version", producerVersion);
            metadata.put("onnx.domain", domain);
            metadata.put("onnx.opset_imports", String.join(",", opsets));
            if (!doc.isEmpty()) metadata.put("onnx.doc_string", doc);
            Map<String,String> extensions = new LinkedHashMap<>(graph.extensions);
            extensions.put("onnx.graph_node_count", Integer.toString(graph.operations.size()));
            extensions.put("onnx.graph_initializer_count", Integer.toString(graph.tensors.size()));
            extensions.put("onnx.reader.fidelity", "graph-topology-and-initializer-metadata; attributes-and-non-raw-tensor-values-not-materialized");
            graph.extensions.put("onnx.graph_name", graph.name );
            if (!graph.doc.isEmpty()) graph.extensions.put("onnx.graph_doc_string", graph.doc);\n            GraphDescriptor descriptor = new GraphDescriptor(
                    graph.name.isBlank() ? "main" : graph.name, graph.values, graph.operations,
                    new GraphSignature(graph.inputs, graph.outputs), List.of(), graph.extensions);
            return new ModelDescriptor(ModelIdentity.of(file.getFileName().toString()),
                    domain.isBlank() ? "onnx" : domain, "ONNX", metadata, extensions, graph.tensors,
                    Optional.empty(), Optional.of(new GraphCollection(List.of(descriptor))),
                    Optional.empty(), Optional.empty(), Map.of());
        } catch (IllegalArgumentException | ArithmeticException malformed) {
            throw new IOException("Invalid ONNX ModelProto: " + file + ": " + malformed.getMessage(), malformed);
        }
    }

    private static GraphData parseGraph(WireReader in, Path file) throws IOException {
        GraphData g = new GraphData();
        while (in.hasRemaining()) {
            int tag = in.tag();
            switch (tag >>> 3) {
                case 1 -> g.pendingNodes.add(parseNode(in.message()));
                case 2 -> g.name = in.string();
                case 5 -> g.addTensor(parseTensor(in.message(), file));
                case 10 -> g.doc = in.string();
                case 11 -> g.addValue(parseValueInfo(in.message()), true);
                case 12 -> g.addValue(parseValueInfo(in.message()), false);
                case 13 -> g.addValue(parseValueInfo(in.message()), null);
                default -> in.skip(tag & 7);
            }
        }
        g.finish();
        return g;
    }

    private static NodeData parseNode(WireReader in) throws IOException {
        NodeData n = new NodeData();
        while (in.hasRemaining()) {
            int tag = in.tag();
            switch (tag >>> 3) {
                case 1 -> n.inputs.add(in.string());
                case 2 -> n.outputs.add(in.string());
                case 3 -> n.name = in.string();
                case 4 -> n.op = in.string();
                case 6 -> n.doc = in.string();
                case 7 -> n.domain = in.string();
                default -> in.skip(tag & 7);
            }
        }
        return n;
    }

    private static TensorData parseTensor(WireReader in, Path file) throws IOException {
        TensorData t = new TensorData();
        t.source = file.toUri();
        t.container = file.getFileName().toString();
        while (in.hasRemaining()) {
            int tag = in.tag();
            switch (tag >>> 3) {
                case 1 -> { if ((tag & 7) == 2) { WireReader packed=in.message(); while(packed.hasRemaining()) t.shape.add(packed.varint()); } else t.shape.add(in.varint()); }
                case 2 -> t.type = Math.toIntExact(in.varint());
                case 8 -> t.name = in.string();
                case 9 -> { long n=in.length(); t.rawOffset=in.position(); t.rawLength=n; in.advance(n); }
                case 12 -> t.doc = in.string();
                case 13 -> { Map.Entry<String,String> e=parseStringEntry(in.message()); t.external.put(e.getKey(),e.getValue()); }
                case 14 -> t.externalData = in.varint() == 1;
                case 4,5,6,7,10,11 -> { t.typedData=true; in.skip(tag & 7); }
                default -> in.skip(tag & 7);
            }
        }
        if (t.name.isBlank()) throw new IOException("ONNX initializer has an empty name");
        return t;
    }

    private static ValueData parseValueInfo(WireReader in) throws IOException {
        ValueData v=new ValueData();
        while(in.hasRemaining()) { int tag=in.tag(); switch(tag>>>3) {
            case 1 -> v.name=in.string(); case 2 -> v.type=parseType(in.message()); case 3 -> v.doc=in.string();
            default -> in.skip(tag&7);
        }}
        return v;
    }
    private static TensorType parseType(WireReader in) throws IOException {
        TensorType type=TensorType.of(TensorDataType.opaque("onnx.unknown"),TensorShape.scalar());
        while(in.hasRemaining()) { int tag=in.tag(); if((tag>>>3)==1) type=parseTensorType(in.message()); else in.skip(tag&7); }
        return type;
    }
    private static TensorType parseTensorType(WireReader in) throws IOException {
        int element=0; List<Dimension> dims=new ArrayList<>();
        while(in.hasRemaining()) { int tag=in.tag(); switch(tag>>>3) {
            case 1 -> element=Math.toIntExact(in.varint()); case 2 -> dims=parseShape(in.message()); default -> in.skip(tag&7);
        }}
        return TensorType.of(dataType(element),new TensorShape(dims));
    }
    private static List<Dimension> parseShape(WireReader in) throws IOException {
        List<Dimension> dims=new ArrayList<>();
        while(in.hasRemaining()) { int tag=in.tag(); if((tag>>>3)==1) dims.add(parseDimension(in.message())); else in.skip(tag&7); }
        return dims;
    }
    private static Dimension parseDimension(WireReader in) throws IOException {
        Dimension d=null;
        while(in.hasRemaining()) { int tag=in.tag(); if((tag>>>3)==1) d=Dimension.fixed(in.varint()); else if((tag>>>3)==2) d=Dimension.symbolic(in.string()); else in.skip(tag&7); }
        return d==null?Dimension.symbolic("unknown"):d;
    }
    private static String parseOpset(WireReader in) throws IOException {
        String domain=""; long version=0;
        while(in.hasRemaining()) { int tag=in.tag(); if((tag>>>3)==1) domain=in.string(); else if((tag>>>3)==2) version=in.varint(); else in.skip(tag&7); }
        return domain+":"+version;
    }
    private static Map.Entry<String,String> parseStringEntry(WireReader in) throws IOException {
        String k="",v="";
        while(in.hasRemaining()) { int tag=in.tag(); if((tag>>>3)==1) k=in.string(); else if((tag>>>3)==2) v=in.string(); else in.skip(tag&7); }
        return Map.entry(k,v);
    }
    private static TensorDataType dataType(int id) {
        return switch(id) {
            case 1->TensorDataType.F32; case 2->TensorDataType.U8; case 3->TensorDataType.I8;
            case 4->TensorDataType.U16; case 5->TensorDataType.I16; case 6->TensorDataType.I32;
            case 7->TensorDataType.I64; case 9->TensorDataType.BOOL; case 10->TensorDataType.F16;
            case 11->TensorDataType.F64; case 12->TensorDataType.U32; case 13->TensorDataType.U64;
            case 14->TensorDataType.C64; case 15->TensorDataType.C128; case 16->TensorDataType.BF16;
            default->TensorDataType.opaque("onnx.element_type."+id);
        };
    }

    private static final class GraphData {
        String name="",doc="";
        final List<TensorDescriptor> tensors=new ArrayList<>();
        final List<GraphValue> values=new ArrayList<>();
        final List<OperationDescriptor> operations=new ArrayList<>();
        final List<NodeData> pendingNodes=new ArrayList<>();\n        final List<NodeData> pendingNodes=new ArrayList<>();
        final Map<String,String> inputs=new LinkedHashMap<>(),outputs=new LinkedHashMap<>(),extensions=new LinkedHashMap<>();
        final Map<String,TensorType> types=new LinkedHashMap<>();
        final Set<String> valueIds=new HashSet<>();
        void addTensor(TensorData t) {
            TensorDataType dtype=dataType(t.type); TensorShape shape=new TensorShape(t.shape.stream().map(Dimension::fixed).toList());
            TensorType type=TensorType.of(dtype,shape); Map<String,String> ext=new LinkedHashMap<>();
            ext.put("onnx.element_type",Integer.toString(t.type));
            if(!t.doc.isEmpty()) ext.put("onnx.doc_string",t.doc);
            if(!t.external.isEmpty()) ext.put("onnx.external_data",t.external.toString());
            if(t.externalData) ext.put("onnx.data_location","EXTERNAL");
            if(t.typedData) ext.put("onnx.payload_encoding","typed-protobuf-fields");
            PayloadReference payload=t.rawOffset>=0&&!t.externalData
                    ?new PayloadReference(t.source,t.container,t.rawOffset,t.rawLength,PayloadReference.OffsetBasis.CONTAINER):null;
            tensors.add(new TensorDescriptor(t.name,dtype.id(),t.shape,"unknown",null,payload,ext));
            types.put(t.name,type); addValue(t.name,type,t.doc);
        }
        void addValue(ValueData v, Boolean input) {
            if(v.name.isBlank()) return;
            TensorType type=v.type==null?TensorType.of(TensorDataType.opaque("onnx.unknown"),TensorShape.scalar()):v.type;
            types.put(v.name,type); addValue(v.name,type,v.doc);
            if(Boolean.TRUE.equals(input)) inputs.put(v.name,v.name);
            if(Boolean.FALSE.equals(input)) outputs.put(v.name,v.name);
        }
        void addValue(String id,TensorType type,String description) { if(valueIds.add(id)) values.add(new GraphValue(id,type,description)); }
        void addNode(NodeData n) {
            if(n.outputs.isEmpty()) { extensions.put("onnx.node."+operations.size(),n.op+":"+n.name); return; }
            for(String id:n.inputs) if(!id.isBlank()) types.putIfAbsent(id,TensorType.of(TensorDataType.opaque("onnx.unknown"),TensorShape.scalar()));
            for(String id:n.outputs) types.putIfAbsent(id,TensorType.of(TensorDataType.opaque("onnx.unknown"),TensorShape.scalar()));
            for(String id:n.inputs) if(!id.isBlank()) addValue(id,types.get(id),"");
            for(String id:n.outputs) addValue(id,types.get(id),"");
            Map<String,List<String>> ins=new LinkedHashMap<>(); for(int i=0;i<n.inputs.size();i++) if(!n.inputs.get(i).isBlank()) ins.put("input_"+i,List.of(n.inputs.get(i)));
            Map<String,String> outs=new LinkedHashMap<>(); for(int i=0;i<n.outputs.size();i++) outs.put("output_"+i,n.outputs.get(i));
            Map<String,String> ext=new LinkedHashMap<>(); if(!n.domain.isEmpty()) ext.put("onnx.domain",n.domain); if(!n.doc.isEmpty()) ext.put("onnx.doc_string",n.doc);
            String id=n.name.isBlank()?"node_"+operations.size():n.name+"#"+operations.size();
            operations.add(new OperationDescriptor(id,n.op.isBlank()?"onnx.unknown":n.op,ins,outs,Map.of(),ext));
        }
        void finish() { for(NodeData node:pendingNodes) addNode(node); for(var e:types.entrySet()) addValue(e.getKey(),e.getValue(),""); }
    }
    private static final class TensorData {
        String name="",doc="",container=""; int type; long rawOffset=-1,rawLength;
        java.net.URI source; boolean typedData,externalData;
        final List<Long> shape=new ArrayList<>(); final Map<String,String> external=new LinkedHashMap<>();
    }
    private static final class ValueData { String name="",doc=""; TensorType type; }
    private static final class NodeData { String name="",op="",doc="",domain=""; final List<String> inputs=new ArrayList<>(),outputs=new ArrayList<>(); }

    /** Bounded positional reader: large raw_data fields are skipped without heap allocation. */
    private static final class WireReader {
        final FileChannel channel; final long limit; long position;
        WireReader(FileChannel c,long start,long end){channel=c;position=start;limit=end;}
        boolean hasRemaining(){return position<limit;} long position(){return position;}
        int tag() throws IOException { long v=varint(); if(v==0||v>Integer.MAX_VALUE) throw new IOException("invalid protobuf tag"); return (int)v; }
        long varint() throws IOException {
            long value=0; int shift=0;
            while(shift<64){int b=readByte();if(shift==63&&(b&0xfe)!=0)throw new IOException("protobuf varint overflow");value|=(long)(b&127)<<shift;if((b&128)==0)return value;shift+=7;}
            throw new IOException("unterminated protobuf varint");
        }
        long length() throws IOException {long n=varint();if(n<0||n>limit-position)throw new IOException("protobuf field exceeds message boundary");return n;}
        String string() throws IOException {long n=length();if(n>16*1024*1024)throw new IOException("protobuf string exceeds 16 MiB");return new String(readBytes((int)n),StandardCharsets.UTF_8);}
        WireReader message() throws IOException {long n=length();long end=Math.addExact(position,n);WireReader child=new WireReader(channel,position,end);position=end;return child;}
        void advance(long n)throws IOException{if(n<0||n>limit-position)throw new IOException("protobuf payload exceeds message boundary");position+=n;}
        void skip(int wire)throws IOException{switch(wire){case 0->varint();case 1->advance(8);case 2->advance(length());case 5->advance(4);default->throw new IOException("unsupported protobuf wire type "+wire);}}
        int readByte()throws IOException{if(position>=limit)throw new IOException("truncated protobuf");ByteBuffer b=ByteBuffer.allocate(1);if(channel.read(b,position)!=1)throw new IOException("truncated protobuf");position++;return b.array()[0]&255;}
        byte[] readBytes(int n)throws IOException{if(n<0||n>limit-position)throw new IOException("truncated protobuf field");byte[] out=new byte[n];ByteBuffer b=ByteBuffer.wrap(out);long p=position;while(b.hasRemaining()){int r=channel.read(b,p);if(r<0)throw new IOException("truncated protobuf field");p+=r;}position+=n;return out;}
    }
}
