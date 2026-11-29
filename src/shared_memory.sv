`default_nettype none
`timescale 1ns/1ns

// Per-core storage with combinational reads and clocked writes.
module shared_memory #(
    parameter ADDR_BITS = 6,
    parameter DATA_BITS = 16,
    parameter NUM_CHANNELS = 4
) (
    input wire clk,

    input reg [NUM_CHANNELS-1:0] mem_read_valid,
    input reg [ADDR_BITS-1:0] mem_read_address [NUM_CHANNELS-1:0],
    output wire [NUM_CHANNELS-1:0] mem_read_ready,
    output wire [DATA_BITS-1:0] mem_read_data [NUM_CHANNELS-1:0],
    input reg [NUM_CHANNELS-1:0] mem_write_valid,
    input reg [ADDR_BITS-1:0] mem_write_address [NUM_CHANNELS-1:0],
    input reg [DATA_BITS-1:0] mem_write_data [NUM_CHANNELS-1:0],
    output wire [NUM_CHANNELS-1:0] mem_write_ready
);
    // Each block must initialize the words it reads.
    reg [DATA_BITS-1:0] words [(1 << ADDR_BITS)-1:0];

    assign mem_read_ready = mem_read_valid;
    assign mem_write_ready = mem_write_valid;

    genvar ch;
    generate
        for (ch = 0; ch < NUM_CHANNELS; ch = ch + 1) begin : channels
            assign mem_read_data[ch] = words[mem_read_address[ch]];
        end
    endgenerate

    always @(posedge clk) begin
        for (int i = 0; i < NUM_CHANNELS; i = i + 1) begin
            if (mem_write_valid[i]) begin
                words[mem_write_address[i]] <= mem_write_data[i];
            end
        end
    end
endmodule
