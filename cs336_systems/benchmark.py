from cs336_basics.model import BasicsTransformerLM
import timeit
import torch

def benchmark(vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float, w: int, n: int, batch_size: int, ):
    tf = BasicsTransformerLM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta)

    # first gen random data
    rand_data = torch.randint(
    low=0,
    high=vocab_size,
    size=(batch_size, context_length),
    dtype=torch.long,
)



    # warmup run
    for _ in range(w):
        tf.forward(rand_data)

    #start time:
    start = timeit.default_timer()  
    for _ in range(n):
        tf.forward(rand_data)
        torch.cuda.synchronize()

    # end time
    end = timeit.default_timer()
    
    print(f"Time for {n} passes: {end}")
    return end - start

if __name__ == "__main__":
    vocab_size = 10_000
    batch_size = 4
    context_length = 128
    d_model = 768
    d_ff = 3072
    num_layers = 12
    num_heads = 12
    rope_theta = 10_000
    w = 2
    n = 10

    benchmark(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, w, n, batch_size)