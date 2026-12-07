`default_nettype none
`timescale 1ns/1ns

// Arbitrate fetcher or LSU requests across external memory channels.
module controller #(
    parameter ADDR_BITS = 8,
    parameter DATA_BITS = 16,
    parameter NUM_CONSUMERS = 4,
    parameter NUM_CHANNELS = 1,
    parameter WRITE_ENABLE = 1
) (
    input wire clk,
    input wire reset,

    // Consumer Interface (Fetchers / LSUs)
    input reg [NUM_CONSUMERS-1:0] consumer_read_valid,
    input reg [ADDR_BITS-1:0] consumer_read_address [NUM_CONSUMERS-1:0],
    output reg [NUM_CONSUMERS-1:0] consumer_read_ready,
    output reg [DATA_BITS-1:0] consumer_read_data [NUM_CONSUMERS-1:0],
    input reg [NUM_CONSUMERS-1:0] consumer_write_valid,
    input reg [ADDR_BITS-1:0] consumer_write_address [NUM_CONSUMERS-1:0],
    input reg [DATA_BITS-1:0] consumer_write_data [NUM_CONSUMERS-1:0],
    output reg [NUM_CONSUMERS-1:0] consumer_write_ready,

    // Memory Interface (Data / Program)
    output reg [NUM_CHANNELS-1:0] mem_read_valid,
    output reg [ADDR_BITS-1:0] mem_read_address [NUM_CHANNELS-1:0],
    input reg [NUM_CHANNELS-1:0] mem_read_ready,
    input reg [DATA_BITS-1:0] mem_read_data [NUM_CHANNELS-1:0],
    output reg [NUM_CHANNELS-1:0] mem_write_valid,
    output reg [ADDR_BITS-1:0] mem_write_address [NUM_CHANNELS-1:0],
    output reg [DATA_BITS-1:0] mem_write_data [NUM_CHANNELS-1:0],
    input reg [NUM_CHANNELS-1:0] mem_write_ready
);
    localparam IDLE = 3'b000,
        READ_WAITING = 3'b010,
        WRITE_WAITING = 3'b011,
        READ_RELAYING = 3'b100,
        WRITE_RELAYING = 3'b101;
    localparam CONSUMER_BITS = (NUM_CONSUMERS > 1) ? $clog2(NUM_CONSUMERS) : 1;
    localparam TREE_LEAVES = 1 << CONSUMER_BITS;

    reg [2:0] controller_state [NUM_CHANNELS-1:0];
    reg [CONSUMER_BITS-1:0] current_consumer [NUM_CHANNELS-1:0];
    reg [NUM_CONSUMERS-1:0] channel_serving_consumer;

    // Chain consumer claims across channels using a balanced priority tree per channel.
    wire [NUM_CHANNELS:0][NUM_CONSUMERS-1:0] claimed;
    wire [NUM_CHANNELS-1:0] grant_valid;
    wire [CONSUMER_BITS-1:0] grant_idx [NUM_CHANNELS-1:0];
    wire [NUM_CHANNELS-1:0] grant_is_write;

    assign claimed[0] = channel_serving_consumer;

    genvar ch, node, leaf;
    generate
        for (ch = 0; ch < NUM_CHANNELS; ch = ch + 1) begin : channel_arb
            wire [NUM_CONSUMERS-1:0] cur_claimed = claimed[ch];
            wire [2:0] ch_state = controller_state[ch];
            wire [CONSUMER_BITS-1:0] ch_consumer = current_consumer[ch];
            wire [2*TREE_LEAVES-1:1] tree_valid;
            wire [CONSUMER_BITS-1:0] tree_idx [2*TREE_LEAVES-1:1];

            for (leaf = 0; leaf < TREE_LEAVES; leaf = leaf + 1) begin : leaves
                if (leaf < NUM_CONSUMERS) begin : active_leaf
                    wire req_write = (WRITE_ENABLE != 0) && consumer_write_valid[leaf];
                    assign tree_valid[TREE_LEAVES + leaf] = !cur_claimed[leaf]
                        && (consumer_read_valid[leaf] || req_write);
                end else begin : pad_leaf
                    assign tree_valid[TREE_LEAVES + leaf] = 1'b0;
                end
                assign tree_idx[TREE_LEAVES + leaf] = CONSUMER_BITS'(leaf);
            end

            for (node = 1; node < TREE_LEAVES; node = node + 1) begin : merge
                assign tree_valid[node] = tree_valid[2*node] | tree_valid[2*node + 1];
                assign tree_idx[node] = tree_valid[2*node] ? tree_idx[2*node] : tree_idx[2*node + 1];
            end

            wire ch_grant_valid = tree_valid[1];
            wire [CONSUMER_BITS-1:0] ch_grant_idx = tree_idx[1];
            wire ch_read_rel = !consumer_read_valid[ch_consumer];
            wire ch_write_rel = (WRITE_ENABLE != 0) && !consumer_write_valid[ch_consumer];

            assign grant_valid[ch] = ch_grant_valid;
            assign grant_idx[ch] = ch_grant_idx;
            assign grant_is_write[ch] = (WRITE_ENABLE != 0) && !consumer_read_valid[ch_grant_idx];

            reg [NUM_CONSUMERS-1:0] next_claimed;
            always @(*) begin
                next_claimed = cur_claimed;
                if (ch_state == IDLE) begin
                    if (ch_grant_valid) begin
                        next_claimed[ch_grant_idx] = 1'b1;
                    end
                end else if (ch_state == READ_RELAYING) begin
                    if (ch_read_rel) begin
                        next_claimed[ch_consumer] = 1'b0;
                    end
                end else if ((WRITE_ENABLE != 0) && ch_state == WRITE_RELAYING) begin
                    if (ch_write_rel) begin
                        next_claimed[ch_consumer] = 1'b0;
                    end
                end
            end
            assign claimed[ch + 1] = next_claimed;
        end
    endgenerate

    always @(posedge clk) begin
        if (reset) begin
            mem_read_valid <= 0;
            mem_write_valid <= 0;
            consumer_read_ready <= 0;
            consumer_write_ready <= 0;
            for (int c = 0; c < NUM_CONSUMERS; c = c + 1) begin
                consumer_read_data[c] <= 0;
            end
            for (int i = 0; i < NUM_CHANNELS; i = i + 1) begin
                mem_read_address[i] <= 0;
                mem_write_address[i] <= 0;
                mem_write_data[i] <= 0;
                current_consumer[i] <= 0;
                controller_state[i] <= IDLE;
            end
            channel_serving_consumer <= 0;
        end else begin
            channel_serving_consumer <= claimed[NUM_CHANNELS];
            for (int i = 0; i < NUM_CHANNELS; i = i + 1) begin
                case (controller_state[i])
                    IDLE: begin
                        if (grant_valid[i]) begin
                            current_consumer[i] <= grant_idx[i];
                            if (WRITE_ENABLE && grant_is_write[i]) begin
                                mem_write_valid[i] <= 1;
                                mem_write_address[i] <= consumer_write_address[grant_idx[i]];
                                mem_write_data[i] <= consumer_write_data[grant_idx[i]];
                                controller_state[i] <= WRITE_WAITING;
                            end else begin
                                mem_read_valid[i] <= 1;
                                mem_read_address[i] <= consumer_read_address[grant_idx[i]];
                                controller_state[i] <= READ_WAITING;
                            end
                        end
                    end
                    READ_WAITING: begin
                        if (mem_read_ready[i]) begin
                            mem_read_valid[i] <= 0;
                            consumer_read_ready[current_consumer[i]] <= 1;
                            consumer_read_data[current_consumer[i]] <= mem_read_data[i];
                            controller_state[i] <= READ_RELAYING;
                        end
                    end
                    WRITE_WAITING: begin
                        if (WRITE_ENABLE && mem_write_ready[i]) begin
                            mem_write_valid[i] <= 0;
                            consumer_write_ready[current_consumer[i]] <= 1;
                            controller_state[i] <= WRITE_RELAYING;
                        end
                    end
                    // Hold ready until the consumer drops valid.
                    READ_RELAYING: begin
                        if (!consumer_read_valid[current_consumer[i]]) begin
                            consumer_read_ready[current_consumer[i]] <= 0;
                            controller_state[i] <= IDLE;
                        end
                    end
                    WRITE_RELAYING: begin
                        if (WRITE_ENABLE && !consumer_write_valid[current_consumer[i]]) begin
                            consumer_write_ready[current_consumer[i]] <= 0;
                            controller_state[i] <= IDLE;
                        end
                    end
                    default: ;
                endcase
            end
        end
    end
endmodule
