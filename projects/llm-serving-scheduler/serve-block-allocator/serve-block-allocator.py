import math


def run_block_allocator(num_blocks: int, block_size: int, operations: list[list]) -> dict:
    """
    Replays append and free operations on a paged KV cache and returns what happened.
    """
    free_blocks=num_blocks
    occup_blocks=0
    output={} # -> {A:[0,1,2],B:[3,4]} -> output.values()
    #[["append", "A", 40], ["append", "B", 20], ["append", "A", 8]]
    # used -> [[{A:[{0:16},{1:16},{2:8}],left:8}],[{B:[{3:10}],left:6}]]
    # A -> 0,1,,4,5,3,4,6,7
    indx=[[-1]] # [[0,1,2],[3,4]] #len(indx)->2 sum(len(indx[i]))
    left_space={}
    free_indexes=[]
    total_space=num_blocks*block_size # 16*16 = 256 [3,4,5]
    ans=[]
    
    def space(x):
        total=0
        v=x.values()
        #[[1, 2], [9], [6]]
        for i in v:
            total+=len(i)

        return total
            
        
    for i in operations:
        # space_=space(output)
        # if space_ > num_blocks:
        #     ans.append("out_of_memory")
        #     break 
            
            
        if "append" in i:
            if i[1] in left_space:
                
                if i[2]<= left_space[i[1]]:
                    left_space[i[1]]=left_space[i[1]]-i[2]
                    ans.append("ok")
                else:
                    rem_tokens=i[2]-left_space[i[1]]
                    # left_space[i[1]]=0
                    s_req=math.ceil(rem_tokens/block_size) #3
                    
                    if free_blocks>=s_req:
                        free_blocks=free_blocks-s_req
         
                        remain_space = (block_size - (rem_tokens % block_size)) % block_size
                        # For rem_tokens = 12: (16 - (12 % 16)) % 16 = (16 - 12) % 16 = 4
                        left_space[i[1]]=remain_space
                        # Stage 1: Pull as many as possible from free_indexes
                        take_free = min(s_req, len(free_indexes))
                        allocated = free_indexes[:take_free]
                        del free_indexes[:take_free]
        
                        rem_needed = s_req - take_free
                        if rem_needed > 0:
                            k = indx[-1][-1] + 1
                            range_ = list(range(k, k + rem_needed))
                            indx.append(range_)
                            allocated += range_
        
                        output[i[1]] += allocated
                        ans.append("ok")
                    else:
                        ans.append("out_of_memory")
                    
                
                    
            else:        
                space_req=math.ceil(i[2]/block_size) # 40/16 = 3
                if free_blocks >= space_req:
                    free_blocks -= space_req
                    remain_space = (block_size - (i[2] % block_size)) % block_size
                    left_space[i[1]] = remain_space
    
                    take_free = min(space_req, len(free_indexes))
                    allocated = free_indexes[:take_free]
                    del free_indexes[:take_free]
    
                    rem_needed = space_req - take_free
                    if rem_needed > 0:
                        k = indx[-1][-1] + 1
                        range_ = list(range(k, k + rem_needed))
                        indx.append(range_)
                        allocated += range_
    
                    output[i[1]] = allocated
                    ans.append("ok")

                else:
                    ans.append("out_of_memory")

        elif "free" in i:
            if i[1] in output:
                for e in output[i[1]] :    
                    free_indexes.append(e)
                free_indexes.sort()
                free_blocks += len(output[i[1]])
                del output[i[1]]
                del left_space[i[1]]
            ans.append("ok")

    return {
        "results": ans,
        "block_tables": output,
        "free_blocks": free_blocks,
    }
                
            
            
            
            
            
            

            
            
