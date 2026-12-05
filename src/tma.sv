`default_nettype none
`timescale 1ns/1ns

// Copy rows x cols tiles from global to shared memory, handing one word per cycle to the lowest free port.
module tma #(
    parameter ADDR_BITS = 16,
    parameter DATA_BITS = 16,
    parameter SHARED_ADDR_BITS = 6,
    parameter NUM_PORTS = 4,
    parameter SETUP_CYCLES = 0     // cycles between a copy becoming active and its first word issuing
) (
    input wire clk,
    input wire reset,

    input wire [2:0] core_state,
    input wire decoded_tma_cfg,
    input wire decoded_tma_ld,
    input wire decoded_tma_wait,
    input wire decoded_ret,
    input wire [3:0] decoded_rd_address,
    input wire [7:0] decoded_immediate,
    input wire [DATA_BITS-1:0] rs,
    input wire [DATA_BITS-1:0] rt,
    output wire stall,

    // Global reads, through the registered bridge to the data controller
    output reg [NUM_PORTS-1:0] mem_read_valid,
    output reg [ADDR_BITS-1:0] mem_read_address [NUM_PORTS-1:0],
    input wire [NUM_PORTS-1:0] mem_read_ready,
    input wire [DATA_BITS-1:0] mem_read_data [NUM_PORTS-1:0],

    // Shared writes, port i through lane i's write port
    output reg [NUM_PORTS-1:0] shared_write_valid,
    output reg [SHARED_ADDR_BITS-1:0] shared_write_address [NUM_PORTS-1:0],
    output reg [DATA_BITS-1:0] shared_write_data [NUM_PORTS-1:0],
    input wire [NUM_PORTS-1:0] shared_write_ready
);
    localparam EXECUTE = 3'b101;

    reg [7:0] rows, cols, stride;

    // Queued copies; the head entry is the active one.
    reg [ADDR_BITS-1:0] fifo_base [1:0];
    reg [SHARED_ADDR_BITS-1:0] fifo_dst [1:0];
    reg head;
    reg [1:0] in_flight;

    reg active;
    reg [ADDR_BITS-1:0] row_ptr;
    reg [7:0] col, rows_left;
    reg [SHARED_ADDR_BITS-1:0] dst_ptr;

    // A port that still sees ready from its last read must not reissue: the bridge would hand it stale data.
    wire [NUM_PORTS-1:0] free = ~(mem_read_valid | shared_write_valid | mem_read_ready);
    wire [NUM_PORTS-1:0] pick = free & -free;
    wire setup_done;
    wire push = core_state == EXECUTE && decoded_tma_ld;
    wire load = !active && in_flight != 0;
    wire issue = active && setup_done && rows_left != 0 && free != 0;
    wire pop = active && rows_left == 0 && &free;

    // CFG and RET also wait for every copy: a new descriptor would reshape a queued copy, and a block that
    // exits with reads outstanding leaves stale data in the controller for the next block on this core.
    assign stall = (decoded_tma_ld && in_flight == 2) || (decoded_tma_wait && in_flight > decoded_immediate)
        || ((decoded_tma_cfg || decoded_ret) && in_flight != 0);

    generate
        if (SETUP_CYCLES > 0) begin : setup
            reg [$clog2(SETUP_CYCLES + 1)-1:0] setup_count;
            always @(posedge clk) begin
                if (load) begin
                    setup_count <= SETUP_CYCLES;
                end else if (setup_count != 0) begin
                    setup_count <= setup_count - 1;
                end
            end
            assign setup_done = setup_count == 0;
        end else begin : no_setup
            assign setup_done = 1;
        end
    endgenerate

    always @(posedge clk) begin
        if (reset) begin
            rows <= 0;
            cols <= 0;
            stride <= 0;
            head <= 0;
            in_flight <= 0;
            active <= 0;
            mem_read_valid <= 0;
            mem_read_address <= '{default: 0};
            shared_write_valid <= 0;
            shared_write_address <= '{default: 0};
            shared_write_data <= '{default: 0};
        end else begin
            if (core_state == EXECUTE && decoded_tma_cfg) begin
                case (decoded_rd_address)
                    4'd0: rows <= decoded_immediate;
                    4'd1: cols <= decoded_immediate;
                    4'd2: stride <= decoded_immediate;
                    default: ;
                endcase
            end

            if (push) begin
                fifo_base[head ^ in_flight[0]] <= rs;
                fifo_dst[head ^ in_flight[0]] <= rt[SHARED_ADDR_BITS-1:0];
            end
            in_flight <= in_flight + push - pop;

            if (load) begin
                active <= 1;
                row_ptr <= fifo_base[head];
                dst_ptr <= fifo_dst[head];
                col <= 0;
                rows_left <= cols == 0 ? 8'd0 : rows;
            end
            if (issue) begin
                dst_ptr <= dst_ptr + 1;
                if (col == cols - 8'd1) begin
                    col <= 0;
                    row_ptr <= row_ptr + stride;
                    rows_left <= rows_left - 1;
                end else begin
                    col <= col + 1;
                end
            end
            if (pop) begin
                active <= 0;
                head <= !head;
            end

            for (int i = 0; i < NUM_PORTS; i = i + 1) begin
                if (mem_read_valid[i] && mem_read_ready[i]) begin
                    mem_read_valid[i] <= 0;
                    shared_write_valid[i] <= 1;
                    shared_write_data[i] <= mem_read_data[i];
                end
                if (shared_write_valid[i] && shared_write_ready[i]) begin
                    shared_write_valid[i] <= 0;
                end
                if (issue && pick[i]) begin
                    mem_read_valid[i] <= 1;
                    mem_read_address[i] <= row_ptr + col;
                    shared_write_address[i] <= dst_ptr;
                end
            end
        end
    end
endmodule
