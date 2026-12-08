`default_nettype none
`timescale 1ns/1ns

// Copy rows x cols tiles from global to shared memory, handing one word per cycle to the lowest free port.
// Each warp has its own descriptor and up to 2 copies in a shared in-order queue.
module tma #(
    parameter ADDR_BITS = 16,
    parameter DATA_BITS = 16,
    parameter SHARED_ADDR_BITS = 6,
    parameter NUM_PORTS = 4,
    parameter SETUP_CYCLES = 0,    // cycles between a copy becoming active and its first word issuing
    parameter WARPS = 1,
    localparam WARP_BITS = (WARPS > 1) ? $clog2(WARPS) : 1,
    localparam DEPTH = 2 * WARPS,
    localparam PTR_BITS = $clog2(DEPTH)
) (
    input wire clk,
    input wire reset,
    input wire [WARPS-1:0] warp_reset,

    input wire [WARP_BITS-1:0] warp,   // the active warp, which owns the decoded instruction
    input wire [2:0] core_state,
    input wire decoded_tma_cfg,
    input wire decoded_tma_ld,
    input wire decoded_tma_wait,
    input wire decoded_ret,
    input wire [3:0] decoded_rd_address,
    input wire [7:0] decoded_immediate,
    input wire [DATA_BITS-1:0] rs,
    input wire [SHARED_ADDR_BITS-1:0] rt,
    output wire stall,
    output wire [WARPS-1:0] warp_blocked,   // stalled on the engine, so the scheduler must not resume it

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
    localparam WAIT = 3'b100, EXECUTE = 3'b101;
    localparam SHARED_OFFSET_BITS = (WARPS > 1) ? (SHARED_ADDR_BITS - $clog2(WARPS)) : SHARED_ADDR_BITS;

    reg [7:0] rows [WARPS-1:0], cols [WARPS-1:0], stride [WARPS-1:0];

    // Queued copies; the head entry is the active one.
    reg [ADDR_BITS-1:0] fifo_base [DEPTH-1:0];
    reg [SHARED_ADDR_BITS-1:0] fifo_dst [DEPTH-1:0];
    reg [WARP_BITS-1:0] fifo_owner [DEPTH-1:0];
    reg [PTR_BITS-1:0] head;
    reg [PTR_BITS:0] count;
    reg [1:0] in_flight [WARPS-1:0];   // per warp, so a wait counts only its own copies
    wire [PTR_BITS-1:0] tail = PTR_BITS'(head + count);
    wire [WARP_BITS-1:0] owner = fifo_owner[head];
    wire [1:0] own = in_flight[warp];

    reg active;
    reg [ADDR_BITS-1:0] row_ptr;
    reg [7:0] col, rows_left;
    reg [SHARED_ADDR_BITS-1:0] dst_ptr;

    // A port that still sees ready from its last read must not reissue: the bridge would hand it stale data.
    wire [NUM_PORTS-1:0] free = ~(mem_read_valid | shared_write_valid | mem_read_ready);
    wire [NUM_PORTS-1:0] pick = free & -free;
    wire setup_done;
    wire push = core_state == EXECUTE && decoded_tma_ld;
    wire load = !active && count != 0;
    wire issue = active && setup_done && rows_left != 0 && free != 0;
    wire pop = active && rows_left == 0 && &free;

    // CFG and RET also wait for the warp's copies: a new descriptor would reshape a queued copy, and a block
    // that exits with reads outstanding leaves stale data in the controller for the next block in its slot.
    assign stall = (decoded_tma_ld && own == 2) || (decoded_tma_wait && 8'(own) > decoded_immediate)
        || ((decoded_tma_cfg || decoded_ret) && own != 0);

    if (WARPS > 1) begin : yield
        // A stalled warp may park; it stays blocked until its own count falls to the limit it stalled on.
        // Only its own TMA.LD raises that count, so once unblocked it can resume straight to EXECUTE.
        reg [WARPS-1:0] waiting, limit;
        always @(posedge clk) begin
            if (reset) begin
                waiting <= 0;
            end else begin
                if (core_state == WAIT && stall) begin
                    waiting[warp] <= 1;
                    limit[warp] <= decoded_tma_wait ? decoded_immediate[0] : decoded_tma_ld;
                end else if (core_state == EXECUTE) begin
                    waiting[warp] <= 0;
                end
                for (int w = 0; w < WARPS; w++) begin
                    if (warp_reset[w]) begin
                        waiting[w] <= 0;
                    end
                end
            end
        end
        for (genvar w = 0; w < WARPS; w++) begin : blocked
            assign warp_blocked[w] = (warp == WARP_BITS'(w) && core_state == WAIT && stall)
                || (waiting[w] && in_flight[w] > 2'(limit[w]));
        end
    end else begin : no_yield
        assign warp_blocked = 0;
    end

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
            for (int w = 0; w < WARPS; w++) begin
                rows[w] <= 0;
                cols[w] <= 0;
                stride[w] <= 0;
                in_flight[w] <= 0;
            end
            head <= 0;
            count <= 0;
            active <= 0;
            mem_read_valid <= 0;
            mem_read_address <= '{default: 0};
            shared_write_valid <= 0;
            shared_write_address <= '{default: 0};
            shared_write_data <= '{default: 0};
        end else begin
            if (core_state == EXECUTE && decoded_tma_cfg) begin
                case (decoded_rd_address)
                    4'd0: rows[warp] <= decoded_immediate;
                    4'd1: cols[warp] <= decoded_immediate;
                    4'd2: stride[warp] <= decoded_immediate;
                    default: ;
                endcase
            end
            for (int w = 0; w < WARPS; w++) begin
                if (warp_reset[w]) begin
                    rows[w] <= 0;
                    cols[w] <= 0;
                    stride[w] <= 0;
                end
            end

            if (push) begin
                fifo_base[tail] <= rs;
                fifo_dst[tail] <= rt;
                fifo_owner[tail] <= warp;
            end
            count <= count + push - pop;
            for (int w = 0; w < WARPS; w++) begin
                in_flight[w] <= in_flight[w] + (push && warp == WARP_BITS'(w)) - (pop && owner == WARP_BITS'(w));
            end

            // The owner's descriptor stays fixed while its copies are queued, since its CFG stalls.
            if (load) begin
                active <= 1;
                row_ptr <= fifo_base[head];
                dst_ptr <= fifo_dst[head];
                col <= 0;
                rows_left <= cols[owner] == 0 ? 8'd0 : rows[owner];
            end
            if (issue) begin
                if (WARPS > 1) begin
                    dst_ptr[SHARED_OFFSET_BITS-1:0] <= dst_ptr[SHARED_OFFSET_BITS-1:0] + 1'b1;
                end else begin
                    dst_ptr <= dst_ptr + 1'b1;
                end
                if (col == cols[owner] - 8'd1) begin
                    col <= 0;
                    row_ptr <= row_ptr + ADDR_BITS'(stride[owner]);
                    rows_left <= rows_left - 1;
                end else begin
                    col <= col + 1;
                end
            end
            if (pop) begin
                active <= 0;
                head <= head + 1'b1;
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
                    mem_read_address[i] <= row_ptr + ADDR_BITS'(col);
                    shared_write_address[i] <= dst_ptr;
                end
            end
        end
    end
endmodule
