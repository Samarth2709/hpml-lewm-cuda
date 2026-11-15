`timescale 1ns/1ps
// Testbench: feeds the weight and input streams, logs cycle count, multiply count and a checksum of
// every row memory and scalar register after every operation, and writes the output words.
module tb;
    parameter integer L = 16, W = 8, MAW = 10, WDEPTH = 16, DDEPTH = 16, NCALLS = 1;
    localparam R = 3;
    reg clk = 0, rst = 1, start = 0;
    always #5 clk = ~clk;
    reg [L*W-1:0] wmem [0:WDEPTH-1];
    reg [L*16-1:0] dmem [0:DDEPTH-1];
    integer wptr = 0, dptr = 0, fout, ftrace, fdump, stall = 0, call = 0, total_cycles = 0, dumppc = -1, di;
    reg [31:0] lfsr = 32'hACE1ACE1;
    reg wv = 1, dv = 1, ordy = 1;
    wire w_ready, d_ready, o_valid, done, busy, op_done, en;
    wire [L*16-1:0] o_data; wire [47:0] cyc, mac; wire [9:0] pc;
    wm_engine #(.L(L), .W(W), .MAW(MAW)) dut (
        .clk(clk), .rst(rst), .start(start), .done(done), .busy(busy),
        .w_data(wmem[wptr]), .w_valid(wv), .w_ready(w_ready),
        .d_data(dmem[dptr]), .d_valid(dv), .d_ready(d_ready),
        .o_data(o_data), .o_valid(o_valid), .o_ready(ordy),
        .cyc_active(cyc), .mac_count(mac), .pc(pc), .op_done(op_done), .en(en));

    `define ROWSUM(r) for (i = 0; i < (1 << MAW); i = i + 1) for (l = 0; l < L; l = l + 1) \
        h = h * 64'h100000001B3 + {48'd0, dut.g_row[r].u_mem.mem[i][l*16 +: 16]} + 64'd1;
    function automatic [63:0] csum(input integer dummy);
        reg [63:0] h; integer i, l, r, j;
        begin
            h = 0;
            `ROWSUM(0) `ROWSUM(1) `ROWSUM(2)
            for (r = 0; r < R; r = r + 1) begin
                h = h * 64'h100000001B3 + {48'd0, dut.sc_mean[r*16 +: 16]} + 64'd1;
                h = h * 64'h100000001B3 + {46'd0, dut.sc_rm[r*18 +: 18]} + 64'd1;
                h = h * 64'h100000001B3 + {58'd0, dut.sc_sh[r*6 +: 6]} + 64'd1;
                for (j = 0; j < R; j = j + 1) h = h * 64'h100000001B3 + {46'd0, dut.sc_p[(r*R+j)*18 +: 18]} + 64'd1;
            end
            for (r = 0; r < R; r = r + 1) for (j = 0; j < R; j = j + 1)
                h = h * 64'h100000001B3 + {32'd0, dut.score[(r*R+j)*32 +: 32]} + 64'd1;
            for (r = 0; r < R; r = r + 1) h = h * 64'h100000001B3 + {16'd0, dut.accr[r*48 +: 48]} + 64'd1;
            csum = h;
        end
    endfunction

    initial begin
        $readmemh("wstream.hex", wmem); $readmemh("din.hex", dmem);
        if (!$value$plusargs("stall=%d", stall)) stall = 0;
        if (!$value$plusargs("dumppc=%d", dumppc)) dumppc = -1;
        fout = $fopen("out.hex", "w"); ftrace = $fopen("trace.txt", "w");
        repeat (4) @(posedge clk); rst <= 0; @(posedge clk); start <= 1; @(posedge clk); start <= 0;
    end
    always @(posedge clk) begin
        total_cycles <= total_cycles + 1;
        lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
        if (stall != 0) begin wv <= lfsr[2:0] != 3'd0; dv <= lfsr[5:4] != 2'd0; ordy <= lfsr[9:8] != 2'd0; end
        if (wv && w_ready) wptr <= wptr + 1;
        if (dv && d_ready) dptr <= dptr + 1;
        if (o_valid && ordy) $fwrite(fout, "%h\n", o_data);
        if (op_done && call == 0 && pc == dumppc) begin
            fdump = $fopen("dump.hex", "w");
            for (di = 0; di < (1 << MAW); di = di + 1)
                $fwrite(fdump, "%h %h %h\n", dut.g_row[0].u_mem.mem[di], dut.g_row[1].u_mem.mem[di], dut.g_row[2].u_mem.mem[di]);
            $fwrite(fdump, "S %h %h %h %h %h\n", dut.sc_mean, dut.sc_rm, dut.sc_sh, dut.sc_p, dut.accr);
            $fclose(fdump);
        end
        if (op_done) $fwrite(ftrace, "%0d %0d %0d %h\n", pc, cyc, mac, csum(0));
        if (done && !start && !rst) begin
            if (call + 1 < NCALLS) begin call <= call + 1; wptr <= 0; start <= 1; end
            else begin $fwrite(ftrace, "END %0d %0d\n", wptr, total_cycles); $fclose(fout); $fclose(ftrace); $finish; end
        end else start <= 0;
    end
endmodule
