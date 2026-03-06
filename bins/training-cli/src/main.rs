use ndarray::array;
use engine_core::tensor::{Device, InitKind, Module};
use training_framework::{
    autograd::{AutogradContext, TensorValue},
    loss::cross_entropy_loss,
    nn::{self},
    optimizers::{Adam, SGD},
    training::{run_training_session, TrainingConfig},
};

use training_framework::optimizers::Optimizer;
use training_framework::seq;

fn main() {
    let training_data = [
        (vec![0.0, 0.0], vec![0.0]),
        (vec![0.0, 1.0], vec![1.0]),
        (vec![1.0, 0.0], vec![1.0]),
        (vec![1.0, 1.0], vec![0.0]),
    ];

    let sgd_config = TrainingConfig {
        epochs: 50,
        batch_size: 2,
        l2_alpha: 1e-4,
        learning_rate: 0.1,
    };

    let device = Device::Cpu;
    let autograd_ctx = AutogradContext { device };

    let mlp_sgd = seq![
        nn::Linear::new(2, 8, InitKind::Kaiming, &autograd_ctx),
        nn::ReLU,
        nn::Linear::new(8, 1, InitKind::Xavier, &autograd_ctx),
    ];
    let mut sgd_optimizer = SGD::new(mlp_sgd.parameters(), sgd_config.learning_rate);
    run_training_session("SGD", &mlp_sgd, &mut sgd_optimizer, &training_data, &sgd_config);

    let adam_config = TrainingConfig {
        epochs: 50,
        batch_size: 4,
        l2_alpha: 1e-6,
        learning_rate: 0.05,
    };
    
    let mlp_adam= seq![
        nn::Linear::new(2, 16, InitKind::Kaiming, &autograd_ctx),
        nn::ReLU,
        nn::Linear::new(16, 16, InitKind::Kaiming, &autograd_ctx),
        nn::ReLU,
        nn::Linear::new(16, 1, InitKind::Xavier, &autograd_ctx),
    ];
    let mut adam_optimizer = Adam::new(mlp_adam.parameters(), adam_config.learning_rate);
    run_training_session("Adam", &mlp_adam, &mut adam_optimizer, &training_data, &adam_config);

    // let adam_8bit_config = TrainingConfig {
    //     epochs: 100,
    //     batch_size: 4,
    //     l2_alpha: 1e-6,
    //     learning_rate: 0.1,
    // };
    //
    // let mlp_adam_8bit = Mlp::new(&[2, 3, 1]);
    // let mut adam_8bit_optimizer = Adam8bit::new(mlp_adam_8bit.parameters(), adam_8bit_config.learning_rate);
    // run_training_session("Adam 8 bit", &mlp_adam_8bit, &mut adam_8bit_optimizer, &training_data, &adam_8bit_config);

    run_transformer_task();
}

// TODO: Character-Level Tokenization
fn run_transformer_task() {
    println!("\n--- run_transformer_task ---");

    let vocab_size = 10;
    let seq_len = 4;
    let embed_dim = 16;
    let device = Device::Cpu;

    let autograd_ctx = AutogradContext { device };
    let model = nn::TinyTransformer::new(vocab_size, seq_len, embed_dim, &autograd_ctx);

    let config = TrainingConfig {
        epochs: 100,
        batch_size: 2,
        l2_alpha: 1e-5,
        learning_rate: 0.01,
    };

    let mut optimizer = Adam::new(model.parameters(), config.learning_rate);

    for epoch in 0..config.epochs {
        let batch_data = TensorValue::new(
            ndarray::stack(
                ndarray::Axis(0),
                &[
                    array![0.0, 1.0, 2.0, 3.0].view(),
                    array![5.0, 6.0, 7.0, 8.0].view(),
                ],
            ).expect("stacking failed").into_dyn(),
            &autograd_ctx.device
        );
        
        let next_token_targets = TensorValue::new(
            ndarray::stack(
                ndarray::Axis(0),
                &[
                    array![1.0, 2.0, 3.0, 4.0].view(), // Targets for [0,1,2,3]
                    array![6.0, 7.0, 8.0, 9.0].view(), // Targets for [5,6,7,8]
                ],
            ).expect("stacking failed").into_dyn(),
            &autograd_ctx.device
        );

        optimizer.zero_grad();
        let output = model.forward(&batch_data, &autograd_ctx); // [2, seq_len, num_classes]

        // [B, S, C] -> [B*S, C]
        // [B, S] -> [B*S]
        let logits = output.view(vec![config.batch_size * seq_len, vocab_size]);
        let targets = next_token_targets.view(vec![config.batch_size * seq_len]);

        let loss = cross_entropy_loss(&logits, &targets);

        loss.backward();
        optimizer.step();

        if epoch % 10 == 0 {
            println!("Epoch {}: Loss: {:?}", epoch, loss.data.borrow().data);
        }
    }

    println!("\n--- Transformer Test ---");

    let test_seq = TensorValue::new(array![[4.0, 5.0, 6.0, 7.0]].into_dyn(), &autograd_ctx.device);
    let output_test = model.forward(&test_seq, &autograd_ctx);
    let last_logits = output_test.slice(vec![0..1, (seq_len - 1)..seq_len, 0..vocab_size]);
    let final_logits = last_logits.view(vec![1, vocab_size]);
    println!("Input: [4, 5, 6, 7]");
    println!("Logits for next token: {:?}", final_logits.data.borrow().data);

    let (predicted_token_id, _) = final_logits.data.borrow().data // TODO: use argmax op
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();
    let expected_token_id = 8;
    println!("Predicted next token: {} (Expected: {}) {}", predicted_token_id, expected_token_id, if predicted_token_id == expected_token_id { "✅" } else { "❌" });

    let train_seq = TensorValue::new(array![[0.0, 1.0, 2.0, 3.0]].into_dyn(), &autograd_ctx.device);
    let output_train = model.forward(&train_seq, &autograd_ctx);
    let last_logits_train = output_train.slice(vec![0..1, (seq_len - 1)..seq_len, 0..vocab_size]);
    let final_logits_train = last_logits_train.view(vec![1, vocab_size]);
    println!("\nInput: [0, 1, 2, 3] (from training set)");
    println!("Logits for next token: {:?}", final_logits_train.data.borrow().data);

    let (predicted_token_id_train, _) = final_logits_train.data.borrow().data // TODO: use argmax op
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();
    let expected_token_id_train = 4;
    println!("Predicted next token: {} (Expected: {}) {}", predicted_token_id_train, expected_token_id_train, if predicted_token_id_train == expected_token_id_train { "✅" } else { "❌" });
}