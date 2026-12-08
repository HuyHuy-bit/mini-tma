`default_nettype none
`timescale 1ns/1ns

// Arbitrate fetcher or LSU requests across external memory channels.
// Each channel independently serves consumers c where (c % NUM_CHANNELS) == ch.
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
    input wire [NUM_CONSUMERS-1:0] consumer_read_valid,
    input wire [ADDR_BITS-1:0] consumer_read_address [NUM_CONSUMERS-1:0],
    output wire [NUM_CONSUMERS-1:0] consumer_read_ready,
    output wire [DATA_BITS-1:0] consumer_read_data [NUM_CONSUMERS-1:0],
    input wire [NUM_CONSUMERS-1:0] consumer_write_valid,
    input wire [ADDR_BITS-1:0] consumer_write_address [NUM_CONSUMERS-1:0],
    input wire [DATA_BITS-1:0] consumer_write_data [NUM_CONSUMERS-1:0],
    output wire [NUM_CONSUMERS-1:0] consumer_write_ready,

    // Memory Interface (Data / Program)
    output wire [NUM_CHANNELS-1:0] mem_read_valid,
    output wire [ADDR_BITS-1:0] mem_read_address [NUM_CHANNELS-1:0],
    input wire [NUM_CHANNELS-1:0] mem_read_ready,
    input wire [DATA_BITS-1:0] mem_read_data [NUM_CHANNELS-1:0],
    output wire [NUM_CHANNELS-1:0] mem_write_valid,
    output wire [ADDR_BITS-1:0] mem_write_address [NUM_CHANNELS-1:0],
    output wire [DATA_BITS-1:0] mem_write_data [NUM_CHANNELS-1:0],
    input wire [NUM_CHANNELS-1:0] mem_write_ready
);
    localparam IDLE = 3'b000,
        READ_WAITING = 3'b010,
        WRITE_WAITING = 3'b011,
        READ_RELAYING = 3'b100,
        WRITE_RELAYING = 3'b101;

    genvar ch, s, leaf, node;
    generate
        for (ch = 0; ch < NUM_CHANNELS; ch = ch + 1) begin : channel_slice
            localparam int SLICE_CONSUMERS = (NUM_CONSUMERS > ch)
                ? ((NUM_CONSUMERS - 1 - ch) / NUM_CHANNELS + 1)
                : 0;

            if (SLICE_CONSUMERS == 0) begin : empty_slice
                assign mem_read_valid[ch] = 1'b0;
                assign mem_read_address[ch] = {ADDR_BITS{1'b0}};
                assign mem_write_valid[ch] = 1'b0;
                assign mem_write_address[ch] = {ADDR_BITS{1'b0}};
                assign mem_write_data[ch] = {DATA_BITS{1'b0}};
            end else begin : active_slice
                localparam int SLICE_BITS = (SLICE_CONSUMERS > 1) ? $clog2(SLICE_CONSUMERS) : 1;
                localparam int TREE_LEAVES = 1 << SLICE_BITS;

                wire [SLICE_CONSUMERS-1:0] slice_rd_valid;
                wire [ADDR_BITS-1:0] slice_rd_addr [SLICE_CONSUMERS-1:0];
                wire [SLICE_CONSUMERS-1:0] slice_wr_valid;
                wire [ADDR_BITS-1:0] slice_wr_addr [SLICE_CONSUMERS-1:0];
                wire [DATA_BITS-1:0] slice_wr_data [SLICE_CONSUMERS-1:0];

                reg [2:0] ch_state;
                reg [SLICE_BITS-1:0] cur_slot;
                reg ch_mem_rd_valid;
                reg [ADDR_BITS-1:0] ch_mem_rd_addr;
                reg ch_mem_wr_valid;
                reg [ADDR_BITS-1:0] ch_mem_wr_addr;
                reg [DATA_BITS-1:0] ch_mem_wr_data;
                reg [SLICE_CONSUMERS-1:0] ch_rd_ready;
                reg [DATA_BITS-1:0] ch_rd_data [SLICE_CONSUMERS-1:0];
                reg [SLICE_CONSUMERS-1:0] ch_wr_ready;

                for (s = 0; s < SLICE_CONSUMERS; s = s + 1) begin : map_slice
                    localparam int GIDX = s * NUM_CHANNELS + ch;
                    assign slice_rd_valid[s] = consumer_read_valid[GIDX];
                    assign slice_rd_addr[s] = consumer_read_address[GIDX];
                    assign slice_wr_valid[s] = (WRITE_ENABLE != 0) && consumer_write_valid[GIDX];
                    assign slice_wr_addr[s] = consumer_write_address[GIDX];
                    assign slice_wr_data[s] = consumer_write_data[GIDX];
                    assign consumer_read_ready[GIDX] = ch_rd_ready[s];
                    assign consumer_read_data[GIDX] = ch_rd_data[s];
                    assign consumer_write_ready[GIDX] = ch_wr_ready[s];
                end

                assign mem_read_valid[ch] = ch_mem_rd_valid;
                assign mem_read_address[ch] = ch_mem_rd_addr;
                assign mem_write_valid[ch] = ch_mem_wr_valid;
                assign mem_write_address[ch] = ch_mem_wr_addr;
                assign mem_write_data[ch] = ch_mem_wr_data;

                // Balanced binary priority tree over this channel's disjoint consumers.
                wire [2*TREE_LEAVES-1:1] tree_valid;
                wire [SLICE_BITS-1:0] tree_idx [2*TREE_LEAVES-1:1];

                for (leaf = 0; leaf < TREE_LEAVES; leaf = leaf + 1) begin : leaves
                    if (leaf < SLICE_CONSUMERS) begin : active_leaf
                        assign tree_valid[TREE_LEAVES + leaf] = slice_rd_valid[leaf] || slice_wr_valid[leaf];
                    end else begin : pad_leaf
                        assign tree_valid[TREE_LEAVES + leaf] = 1'b0;
                    end
                    assign tree_idx[TREE_LEAVES + leaf] = SLICE_BITS'(leaf);
                end

                for (node = 1; node < TREE_LEAVES; node = node + 1) begin : merge
                    assign tree_valid[node] = tree_valid[2*node] | tree_valid[2*node + 1];
                    assign tree_idx[node] = tree_valid[2*node] ? tree_idx[2*node] : tree_idx[2*node + 1];
                end

                wire grant_valid = tree_valid[1];
                wire [SLICE_BITS-1:0] grant_idx = tree_idx[1];
                wire grant_is_write = (WRITE_ENABLE != 0) && !slice_rd_valid[grant_idx];

                always @(posedge clk) begin
                    if (reset) begin
                        ch_state <= IDLE;
                        cur_slot <= 0;
                        ch_mem_rd_valid <= 0;
                        ch_mem_rd_addr <= 0;
                        ch_mem_wr_valid <= 0;
                        ch_mem_wr_addr <= 0;
                        ch_mem_wr_data <= 0;
                        ch_rd_ready <= 0;
                        ch_wr_ready <= 0;
                        for (int idx = 0; idx < SLICE_CONSUMERS; idx = idx + 1) begin
                            ch_rd_data[idx] <= 0;
                        end
                    end else begin
                        case (ch_state)
                            IDLE: begin
                                if (grant_valid) begin
                                    cur_slot <= grant_idx;
                                    if (grant_is_write) begin
                                        ch_mem_wr_valid <= 1;
                                        ch_mem_wr_addr <= slice_wr_addr[grant_idx];
                                        ch_mem_wr_data <= slice_wr_data[grant_idx];
                                        ch_state <= WRITE_WAITING;
                                    end else begin
                                        ch_mem_rd_valid <= 1;
                                        ch_mem_rd_addr <= slice_rd_addr[grant_idx];
                                        ch_state <= READ_WAITING;
                                    end
                                end
                            end
                            READ_WAITING: begin
                                if (mem_read_ready[ch]) begin
                                    ch_mem_rd_valid <= 0;
                                    ch_rd_ready[cur_slot] <= 1;
                                    ch_rd_data[cur_slot] <= mem_read_data[ch];
                                    ch_state <= READ_RELAYING;
                                end
                            end
                            WRITE_WAITING: begin
                                if (WRITE_ENABLE && mem_write_ready[ch]) begin
                                    ch_mem_wr_valid <= 0;
                                    ch_wr_ready[cur_slot] <= 1;
                                    ch_state <= WRITE_RELAYING;
                                end
                            end
                            READ_RELAYING: begin
                                if (!slice_rd_valid[cur_slot]) begin
                                    ch_rd_ready[cur_slot] <= 0;
                                    ch_state <= IDLE;
                                end
                            end
                            WRITE_RELAYING: begin
                                if (WRITE_ENABLE && !slice_wr_valid[cur_slot]) begin
                                    ch_wr_ready[cur_slot] <= 0;
                                    ch_state <= IDLE;
                                end
                            end
                            default: ;
                        endcase
                    end
                end
            end
        end
    endgenerate
endmodule
