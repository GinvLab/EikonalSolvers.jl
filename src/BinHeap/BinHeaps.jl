#
# MIT License
# Copyright (c) 2019 Andrea Zunino
#

#######################################################
##               BinHeap                             ##
#######################################################
"""
    Binary heaps (min/max)

     IMPORTANT: make sure the handle is unique!
      Check is commented out because it slows things down...

# Exports

$(EXPORTS)
"""
module BinHeaps

using DocStringExtensions

export BinHeapMax,BinHeapMin,topval_heap
export init_maxheap,build_maxheap!
export insert_maxheap!,update_node_maxheap!,pop_maxheap!
export init_minheap,build_minheap!
export insert_minheap!,update_node_minheap!,pop_minheap!

##=============================================================

"""
$(TYPEDEF)

# Fields

$(TYPEDFIELDS)
"""
struct BinHeapMax
    Nmax::Int64
    Nh::Base.RefValue{Int64}
    nodes::Vector{Float64}
    handles::Vector{Int64}
    idxhan::Vector{Int64}
end

"""
$(TYPEDEF)

# Fields

$(TYPEDFIELDS)
"""
struct BinHeapMin
    Nmax::Int64
    Nh::Base.RefValue{Int64}
    nodes::Vector{Float64}
    handles::Vector{Int64}
    idxhan::Vector{Int64}
end

##=============================================================

"""
$(TYPEDSIGNATURES)
"""
@inline index_parent(i::Integer) = i >> 1
"""
$(TYPEDSIGNATURES)
"""
@inline index_leftchild(i::Integer) = i << 1
"""
$(TYPEDSIGNATURES)
"""
@inline index_rightchild(i::Integer) = (i << 1) | 1

##=============================================================
##            General stuff
##=============================================================

"""
$(TYPEDSIGNATURES)
"""
@inline function swap_nodes_heap!(h::Union{BinHeapMax,BinHeapMin},p::Integer,q::Integer)
    @inbounds begin
        ptmp_node = h.nodes[p]
        ptmp_handle = h.handles[p]
        q_handle = h.handles[q]
        h.nodes[p] = h.nodes[q]
        h.nodes[q] = ptmp_node
        h.handles[p] = q_handle
        h.handles[q] = ptmp_handle
        h.idxhan[q_handle] = p
        h.idxhan[ptmp_handle] = q
    end
    return
end

"""
$(TYPEDSIGNATURES)
"""
@inline function topval_heap(h::Union{BinHeapMax,BinHeapMin})
    @inbounds return h.nodes[1],h.handles[1]
end

##=============================================================
##               MAX stuff
##=============================================================

"""
$(TYPEDSIGNATURES)
"""
function init_maxheap(Nmax::Integer)
    values  = zeros(Float64,Nmax)
    handles = zeros(Int64,Nmax)
    idxhan  = zeros(Int64,Nmax)
    return BinHeapMax(Nmax,Ref(0),values,handles,idxhan)
end

@inline function sift_up_max!(nodes::Vector{Float64},handles::Vector{Int64},idxhan::Vector{Int64},
                              i::Int64,val::Float64,handle::Int64)
    @inbounds while i > 1
        p = index_parent(i)
        pval = nodes[p]
        if pval < val
            phan = handles[p]
            nodes[i] = pval
            handles[i] = phan
            idxhan[phan] = i
            i = p
        else
            break
        end
    end
    @inbounds begin
        nodes[i] = val
        handles[i] = handle
        idxhan[handle] = i
    end
    return i
end

@inline function sift_down_max!(nodes::Vector{Float64},handles::Vector{Int64},idxhan::Vector{Int64},
                                nh::Int64,i::Int64,val::Float64,handle::Int64)
    @inbounds while true
        l = index_leftchild(i)
        if l > nh
            break
        end
        r = l + 1
        largest = i
        largest_val = val
        lval = nodes[l]
        if lval > largest_val
            largest = l
            largest_val = lval
        end
        if r <= nh
            rval = nodes[r]
            if rval > largest_val
                largest = r
                largest_val = rval
            end
        end
        if largest != i
            chan = handles[largest]
            nodes[i] = largest_val
            handles[i] = chan
            idxhan[chan] = i
            i = largest
        else
            break
        end
    end
    @inbounds begin
        nodes[i] = val
        handles[i] = handle
        idxhan[handle] = i
    end
    return i
end

"""
$(TYPEDSIGNATURES)
"""
function build_maxheap!(values::Array{Float64,1},Nmax::Integer,
                        handles::Array{Int64,1})
    @assert size(values,1)==size(handles,1)
    Nh = size(values,1)
    values2  = zeros(Float64,Nmax)
    handles2 = zeros(Int64,Nmax)
    idxhan2  = zeros(Int64,Nmax)
    copyto!(values2, 1, values, 1, Nh)
    copyto!(handles2, 1, handles, 1, Nh)
    @inbounds for i=1:Nh
        idxhan2[handles2[i]] = i
    end
    h = BinHeapMax(Nmax,Ref(Nh),values2,handles2,idxhan2)
    for i = (Nh >> 1):-1:1
        max_heapify!(h,i)
    end
    return h
end

"""
$(TYPEDSIGNATURES)
"""
@inline function max_heapify!(h::BinHeapMax,i::Int64)
    nh = h.Nh[]
    if i <= nh
        @inbounds val = h.nodes[i]
        @inbounds han = h.handles[i]
        sift_down_max!(h.nodes, h.handles, h.idxhan, nh, i, val, han)
    end
    return
end

"""
$(TYPEDSIGNATURES)
"""
@inline function update_node_maxheap!(h::BinHeapMax,val::Float64,handle::Int64)
    @inbounds i = h.idxhan[handle]
    @inbounds oldval = h.nodes[i]
    if val > oldval
        sift_up_max!(h.nodes, h.handles, h.idxhan, i, val, handle)
    elseif val < oldval
        nh = h.Nh[]
        if i < nh
            sift_down_max!(h.nodes, h.handles, h.idxhan, nh, i, val, handle)
        else
            @inbounds h.nodes[i] = val
        end
    end
    return
end

"""
$(TYPEDSIGNATURES)
"""
@inline function insert_maxheap!(h::BinHeapMax,val::Float64,handle::Int64)
    nh = h.Nh[] + 1
    @assert h.Nmax >= nh
    h.Nh[] = nh
    sift_up_max!(h.nodes, h.handles, h.idxhan, nh, val, handle)
    return
end

"""
$(TYPEDSIGNATURES)
"""
@inline function pop_maxheap!(h::BinHeapMax)
    nh = h.Nh[]
    @inbounds begin
        poppedtophandle = h.handles[1]
        poppedval = h.nodes[1]
        last_val = h.nodes[nh]
        last_han = h.handles[nh]
        h.nodes[nh] = 0.0
        h.handles[nh] = 0
        h.idxhan[poppedtophandle] = 0
    end
    nh_new = nh - 1
    h.Nh[] = nh_new
    if nh_new >= 1
        sift_down_max!(h.nodes, h.handles, h.idxhan, nh_new, 1, last_val, last_han)
    end
    return poppedtophandle,poppedval
end

##=============================================================
##               MIN stuff
##=============================================================

"""
$(TYPEDSIGNATURES)
"""
function init_minheap(Nmax::Integer)
    values  = zeros(Float64,Nmax)
    handles = zeros(Int64,Nmax)
    idxhan  = zeros(Int64,Nmax)
    return BinHeapMin(Nmax,Ref(0),values,handles,idxhan)
end

@inline function sift_up_min!(nodes::Vector{Float64},handles::Vector{Int64},idxhan::Vector{Int64},
                              i::Int64,val::Float64,handle::Int64)
    @inbounds while i > 1
        p = index_parent(i)
        pval = nodes[p]
        if pval > val
            phan = handles[p]
            nodes[i] = pval
            handles[i] = phan
            idxhan[phan] = i
            i = p
        else
            break
        end
    end
    @inbounds begin
        nodes[i] = val
        handles[i] = handle
        idxhan[handle] = i
    end
    return i
end

@inline function sift_down_min!(nodes::Vector{Float64},handles::Vector{Int64},idxhan::Vector{Int64},
                                nh::Int64,i::Int64,val::Float64,handle::Int64)
    @inbounds while true
        l = index_leftchild(i)
        if l > nh
            break
        end
        r = l + 1
        smallest = i
        smallest_val = val
        lval = nodes[l]
        if lval < smallest_val
            smallest = l
            smallest_val = lval
        end
        if r <= nh
            rval = nodes[r]
            if rval < smallest_val
                smallest = r
                smallest_val = rval
            end
        end
        if smallest != i
            chan = handles[smallest]
            nodes[i] = smallest_val
            handles[i] = chan
            idxhan[chan] = i
            i = smallest
        else
            break
        end
    end
    @inbounds begin
        nodes[i] = val
        handles[i] = handle
        idxhan[handle] = i
    end
    return i
end

"""
$(TYPEDSIGNATURES)
"""
function build_minheap!(values::Array{Float64,1},Nmax::Integer,
                        handles::Array{Int64,1})
    @assert size(values,1)==size(handles,1)
    Nh = size(values,1)
    values2  = zeros(Float64,Nmax)
    handles2 = zeros(Int64,Nmax)
    idxhan2  = zeros(Int64,Nmax)
    copyto!(values2, 1, values, 1, Nh)
    copyto!(handles2, 1, handles, 1, Nh)
    @inbounds for i=1:Nh
        idxhan2[handles2[i]] = i
    end
    h = BinHeapMin(Nmax,Ref(Nh),values2,handles2,idxhan2)
    for i = (Nh >> 1):-1:1
        min_heapify!(h,i)
    end
    return h
end

@inline function min_heapify!(h::BinHeapMin,i::Int64)
    nh = h.Nh[]
    if i <= nh
        @inbounds val = h.nodes[i]
        @inbounds han = h.handles[i]
        sift_down_min!(h.nodes, h.handles, h.idxhan, nh, i, val, han)
    end
    return
end

"""
$(TYPEDSIGNATURES)
"""
@inline function update_node_minheap!(h::BinHeapMin,val::Float64,handle::Int64)
    @inbounds i = h.idxhan[handle]
    @inbounds oldval = h.nodes[i]
    if val < oldval
        sift_up_min!(h.nodes, h.handles, h.idxhan, i, val, handle)
    elseif val > oldval
        nh = h.Nh[]
        if i < nh
            sift_down_min!(h.nodes, h.handles, h.idxhan, nh, i, val, handle)
        else
            @inbounds h.nodes[i] = val
        end
    end
    return
end

"""
$(TYPEDSIGNATURES)
"""
@inline function insert_minheap!(h::BinHeapMin,val::Float64,handle::Int64)
    nh = h.Nh[] + 1
    @assert h.Nmax >= nh
    h.Nh[] = nh
    sift_up_min!(h.nodes, h.handles, h.idxhan, nh, val, handle)
    return
end

"""
$(TYPEDSIGNATURES)
"""
@inline function pop_minheap!(h::BinHeapMin)
    nh = h.Nh[]
    @inbounds begin
        poppedtophandle = h.handles[1]
        poppedval = h.nodes[1]
        last_val = h.nodes[nh]
        last_han = h.handles[nh]
        h.nodes[nh] = 0.0
        h.handles[nh] = 0
        h.idxhan[poppedtophandle] = 0
    end
    nh_new = nh - 1
    h.Nh[] = nh_new
    if nh_new >= 1
        sift_down_min!(h.nodes, h.handles, h.idxhan, nh_new, 1, last_val, last_han)
    end
    return poppedtophandle,poppedval
end

#########################################################
end # end module                                       ##
#########################################################
