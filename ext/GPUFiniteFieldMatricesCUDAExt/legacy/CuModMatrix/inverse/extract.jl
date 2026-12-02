"""
    pluq_apply_paq_kernel!(PAQ, A, p, q, n)

Apply permutations in gather form:
`PAQ[i,j] = A[p[i], q[j]]`.
"""
function pluq_apply_paq_kernel!(PAQ, A, p, q, n::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    if i <= n && j <= n
        PAQ[i, j] = A[p[i], q[j]]
    end
    return
end
