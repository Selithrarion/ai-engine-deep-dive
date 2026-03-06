use std::rc::Rc;
use training_framework::nn;
use engine_core::tensor::{Module, TensorContext};
use graph_compiler::codegen::compile;
use graph_compiler::tracing::{GraphContext, Tracer};

fn main() {
    println!("--- tracing ---");

    let tracer = Tracer::new();
    
    {
        let ctx = GraphContext(tracer.clone());

        let vocab_size = 10;
        let seq_len = 4;
        let embed_dim = 16;
        let model = nn::TinyTransformer::new(vocab_size, seq_len, embed_dim, &ctx);
        
        let batch_size = 2;
        let input = ctx.new_input("input", vec![batch_size, seq_len]);
        
        let _output = model.forward(&input, &ctx);
    }

    let owned_tracer = Rc::try_unwrap(tracer).ok().expect("tracer still in use");
    let mut graph = owned_tracer.into_inner().finish();

    graph.optimize();

    // dbg!(&graph);

    let plan = compile(&graph);
    dbg!(plan);
}