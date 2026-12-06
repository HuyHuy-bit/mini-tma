`default_nettype none
`timescale 1ns/1ns

// Hold a request until the selected memory asserts ready.
module lsu #(
    parameter ADDR_BITS = 16,
    parameter DATA_BITS = 16,
    parameter SHARED_ADDR_BITS = 6
) (
    input wire clk,
    input wire reset,
    input wire enable,

    input reg [2:0] core_state,

    input reg decoded_mem_read_enable,
    input reg decoded_mem_write_enable,
    input reg decoded_mem_shared,

    input reg [DATA_BITS-1:0] rs,
    input reg [DATA_BITS-1:0] rt,

    // Data Memory
    output wire mem_read_valid,
    output wire [ADDR_BITS-1:0] mem_read_address,
    input reg mem_read_ready,
    input reg [DATA_BITS-1:0] mem_read_data,
    output wire mem_write_valid,
    output wire [ADDR_BITS-1:0] mem_write_address,
    output wire [DATA_BITS-1:0] mem_write_data,
    input reg mem_write_ready,

    // Shared Memory
    output wire shared_read_valid,
    output wire [SHARED_ADDR_BITS-1:0] shared_read_address,
    input reg shared_read_ready,
    input reg [DATA_BITS-1:0] shared_read_data,
    output wire shared_write_valid,
    output wire [SHARED_ADDR_BITS-1:0] shared_write_address,
    output wire [DATA_BITS-1:0] shared_write_data,
    input reg shared_write_ready,

    output reg [1:0] lsu_state,
    output reg [DATA_BITS-1:0] lsu_out
);
    localparam IDLE = 2'b00, REQUESTING = 2'b01, WAITING = 2'b10, DONE = 2'b11;

    // Latched at REQUEST so a waiting request survives the decoder moving on
    reg read_valid, write_valid;
    reg is_write, is_shared;
    localparam REQUEST_ADDR_BITS = (ADDR_BITS > SHARED_ADDR_BITS) ? ADDR_BITS : SHARED_ADDR_BITS;
    reg [REQUEST_ADDR_BITS-1:0] address;
    reg [DATA_BITS-1:0] write_data;

    assign mem_read_valid = read_valid && !is_shared;
    assign mem_write_valid = write_valid && !is_shared;
    assign mem_read_address = address[ADDR_BITS-1:0];
    assign mem_write_address = address[ADDR_BITS-1:0];
    assign mem_write_data = write_data;
    assign shared_read_valid = read_valid && is_shared;
    assign shared_write_valid = write_valid && is_shared;
    assign shared_read_address = address[SHARED_ADDR_BITS-1:0];
    assign shared_write_address = address[SHARED_ADDR_BITS-1:0];
    assign shared_write_data = write_data;

    wire read_ready = is_shared ? shared_read_ready : mem_read_ready;
    wire [DATA_BITS-1:0] read_data = is_shared ? shared_read_data : mem_read_data;
    wire write_ready = is_shared ? shared_write_ready : mem_write_ready;

    always @(posedge clk) begin
        if (reset) begin
            lsu_state <= IDLE;
            lsu_out <= 0;
            read_valid <= 0;
            write_valid <= 0;
            address <= 0;
            write_data <= 0;
            is_write <= 0;
            is_shared <= 0;
        end else if (enable) begin
                case (lsu_state)
                    IDLE: begin
                        if (core_state == 3'b011 && (decoded_mem_read_enable || decoded_mem_write_enable)) begin // REQUEST
                            lsu_state <= REQUESTING;
                            is_write <= decoded_mem_write_enable;
                            is_shared <= decoded_mem_shared;
                        end
                    end
                    REQUESTING: begin
                        address <= rs;
                        if(is_write) begin
                            write_valid <= 1'b1;
                            write_data <= rt;
                        end else begin
                            read_valid <= 1;
                        end
                        lsu_state <= WAITING;
                    end
                    WAITING: begin
                        if(is_write) begin
                        if (write_ready) begin
                            write_valid <= 1'b0;
                            lsu_state <= DONE;
                        end
                        end else if (read_ready) begin
                            read_valid <= 1'b0;
                            lsu_out <= read_data;
                            lsu_state <= DONE;
                        end
                    end
                    DONE: begin
                        if (core_state == 3'b110) begin // UPDATE
                            lsu_state <= IDLE;
                        end
                    end
                endcase
        end
    end
endmodule
