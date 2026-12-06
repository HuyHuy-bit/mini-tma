from typing import List, Optional
from .logger import logger

CORE_STATE_MAP = {
    "000": "IDLE",
    "001": "FETCH",
    "010": "DECODE",
    "011": "REQUEST",
    "100": "WAIT",
    "101": "EXECUTE",
    "110": "UPDATE",
    "111": "DONE",
}

FETCHER_STATE_MAP = {"000": "IDLE", "001": "FETCHING", "010": "FETCHED"}

LSU_STATE_MAP = {"00": "IDLE", "01": "REQUESTING", "10": "WAITING", "11": "DONE"}

CONTROLLER_STATE_MAP = {
    "000": "IDLE",
    "010": "READ_WAITING",
    "011": "WRITE_WAITING",
    "100": "READ_RELAYING",
    "101": "WRITE_RELAYING",
}


def format_register(register: int) -> str:
    if register < 13:
        return f"R{register}"
    if register == 13:
        return "%blockIdx"
    if register == 14:
        return "%blockDim"
    if register == 15:
        return "%threadIdx"


def format_instruction(instruction: str) -> str:
    opcode = instruction[0:4]
    rd = format_register(int(instruction[4:8], 2))
    rs = format_register(int(instruction[8:12], 2))
    rt = format_register(int(instruction[12:16], 2))
    condition = "".join(flag for flag, bit in zip("nzp", instruction[4:7]) if bit == "1")
    imm = f"#{int(instruction[8:16], 2)}"

    if opcode == "0000":
        return "NOP"
    elif opcode == "0001":
        return f"BR{condition} {imm}"
    elif opcode == "0010":
        return f"CMP {rs}, {rt}"
    elif opcode == "0011":
        return f"ADD {rd}, {rs}, {rt}"
    elif opcode == "0100":
        return f"SUB {rd}, {rs}, {rt}"
    elif opcode == "0101":
        return f"MUL {rd}, {rs}, {rt}"
    elif opcode == "0110":
        return f"DIV {rd}, {rs}, {rt}"
    elif opcode == "0111":
        return f"LDR {rd}, {rs}"
    elif opcode == "1000":
        return f"STR {rs}, {rt}"
    elif opcode == "1001":
        return f"CONST {rd}, {imm}"
    elif opcode == "1010":
        return f"LDS {rd}, {rs}"
    elif opcode == "1011":
        return f"STS {rs}, {rt}"
    elif opcode == "1100":
        return f"TMA.CFG #{int(instruction[4:8], 2)}, {imm}"
    elif opcode == "1101":
        return f"TMA.LD {rs}, {rt}"
    elif opcode == "1110":
        return f"TMA.WAIT {imm}"
    elif opcode == "1111":
        return "RET"
    return "UNKNOWN"


def format_core_state(core_state: str) -> str:
    return CORE_STATE_MAP[core_state]


def format_fetcher_state(fetcher_state: str) -> str:
    return FETCHER_STATE_MAP[fetcher_state]


def format_lsu_state(lsu_state: str) -> str:
    return LSU_STATE_MAP[lsu_state]


def format_memory_controller_state(controller_state: str) -> str:
    return CONTROLLER_STATE_MAP[controller_state]


def format_registers(registers: List[str]) -> str:
    return ", ".join(
        f"{format_register(i)} = {int(value, 2)}" for i, value in enumerate(reversed(registers))
    )


def format_cycle(dut, cycle_id: int, thread_id: Optional[int] = None):
    logger.debug(
        f"\n================================== Cycle {cycle_id} =================================="
    )
    block_size = int(dut.THREADS_PER_BLOCK.value)
    threads_per_core = block_size * int(dut.WARPS_PER_CORE.value)
    total_threads = int(dut.thread_count.value)
    for core in dut.cores:
        core_id = int(core.i.value)
        if total_threads <= core_id * threads_per_core:
            continue

        instance = core.core_instance
        active = int(instance.active_warp.value)
        enabled = int(instance.thread_count.value)
        threads = sorted(
            (t for t in instance.threads if int(t.i.value) < enabled),
            key=lambda t: int(t.i.value),
        )
        state = format_core_state(str(instance.core_state.value))
        warps = [thread.warps[active] for thread in threads]
        lsu_states = [format_lsu_state(str(warp.lsu_instance.lsu_state.value)) for warp in warps]
        logger.info(
            f"STATE cycle={cycle_id} core={core_id} state={state} lsu={','.join(lsu_states)} "
            f"shared={int(instance.decoded_mem_shared.value)} "
            f"tma={int(instance.decoded_tma_ld.value) | int(instance.decoded_tma_wait.value)}"
        )
        logger.debug(f"\n+--------------------- Core {core.i.value} ---------------------+")

        for thread, warp, lsu_state in zip(threads, warps, lsu_states):
            registers = warp.register_instance
            idx = int(registers.block_id.value) * block_size + int(thread.i.value)
            if thread_id is not None and thread_id != idx:
                continue

            logger.debug(f"\n+-------- Thread {idx} --------+")
            logger.debug("PC:", int(instance.current_pc.value))
            logger.debug("Instruction:", format_instruction(str(instance.instruction.value)))
            logger.debug("Core State:", state)
            logger.debug("Fetcher State:", format_fetcher_state(str(instance.fetcher_state.value)))
            logger.debug("LSU State:", lsu_state)
            logger.debug(
                "Registers:", format_registers([str(item.value) for item in registers.registers])
            )
            logger.debug(f"RS = {int(registers.rs.value)}, RT = {int(registers.rt.value)}")

            source = int(instance.decoded_reg_input_mux.value)
            if source == 0:
                logger.debug("ALU Out:", int(thread.alu_instance.alu_out.value))
            elif source == 1:
                logger.debug("LSU Out:", int(warp.lsu_instance.lsu_out.value))
            elif source == 2:
                logger.debug("Constant:", int(instance.decoded_immediate.value))

        done = (int(instance.warp_done.value) >> active) & 1
        logger.debug("Core Done:", str(done))
