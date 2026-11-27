//! Qwen3.8-27B scheduler slot: the bring-up takes every shared default (no arch-specific batching,
//! restore or write-through hook). The GDN recurrent state rides the slot's SSM entries like Flash-Next's.
